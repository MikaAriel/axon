// Included inside axon::detail. The engine owns all pinned storage and
// performs range checks for every DMA operation, including the last tile.
std::shared_ptr<TransferBuffers> ArrayBatch::prepare_transfer(
        const ArrayContext& ctx, std::size_t bytes, const ArrayDescriptor* destination) {
    auto& state=*ctx.state_;
    require(state.config.device>=0 && !state.config.copy_never && !state.realtime &&
            bytes>=4096 && bytes<=(16u<<20) && bytes%4096==0,
            "expected explicit CUDA and a 4 KiB-aligned tile of 4 KiB to 16 MiB");
    auto result=std::allocate_shared<TransferBuffers>(
        memory::BudgetAllocator<TransferBuffers>{state.host});
    if (destination) {
        auto d=*destination;
        d.device=-1;
        result->destination=ctx.empty(d,true);
    }
    for (unsigned j=0;j<2;++j) {
        const auto count=bytes/sizeof(float);
        result->tiles[j]=ctx.empty({nullptr,0,1,count,count,32,0,-1,1},true);
        result->ready[j]=state.engine->transfer_event();
    }
    return result;
}

void TiledExchange::upload(CudaEngine& gpu,bool bulk,void* device) {
    const std::size_t width=buffers.tiles[0].descriptor().bytes;
    for (std::size_t pos=0,k=0;pos<source.size();++k) {
        const auto j=k%2;
        auto& event=*buffers.ready[j];
        auto* tile=buffers.tiles[j].descriptor().data;
        const auto bytes=std::min(width,source.size()-pos);
        if (k>=2) {
            event.wait(bulk);
            ++waits;
        }
        std::memcpy(tile,source.data()+pos,bytes);
        gpu.copy(static_cast<std::byte*>(device)+pos,tile,bytes,Transfer::h2d,bulk);
        event.record(bulk);
        pos+=bytes;
    }
    // No further host reads. Python can drop its GIL here, and must not
    // reacquire it until this function's caller has released the lane.
    if (input_consumed) input_consumed(token);
}

void TiledExchange::download(CudaEngine& gpu,bool bulk,const void* device) {
    const std::size_t width=buffers.tiles[0].descriptor().bytes;
    const auto count=1+(exclusive.size()-1)/width;
    // Upload, compute and download use one ordered stream. Device writes
    // to a reused tile always follow the last upload reading its content.
    auto enqueue=[&](std::size_t k) {
        const auto j=k%2,pos=k*width;
        gpu.copy(buffers.tiles[j].descriptor().data,static_cast<const std::byte*>(device)+pos,
                 std::min(width,exclusive.size()-pos),Transfer::d2h,bulk);
        buffers.ready[j]->record(bulk);
    };
    enqueue(0);
    if (count>1) enqueue(1);
    for (std::size_t k=0;k<count;++k) {
        const auto j=k%2,pos=k*width;
        buffers.ready[j]->wait(bulk);
        ++waits;
        std::memcpy(exclusive.data()+pos,buffers.tiles[j].descriptor().data,
                    std::min(width,exclusive.size()-pos));
        if (k+2<count) enqueue(k+2);
    }
}
