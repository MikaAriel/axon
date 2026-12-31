#pragma once
#include <axon/array.hpp>
#include <axon/abi/operators.h>

namespace axon::bench {
// Keep the exact same producer, model, consumer, buffers and three waits
// across both routes. Only the two intermediate round trips change.
template<class Slot>
class ResidentPipeline {
    Slot& model;
    ArrayContext arrays;
    Array input,output,source,result,processed,logits;
    OperatorChain pre,post;

    static OperatorChain unary(const ArrayContext& ctx,unsigned op,const Array& x,Array& y) {
        const OperatorNode nodes[]{{op,1,0,UINT64_MAX,UINT64_MAX,1e-5,1}};
        return ctx.prepare_operators(nodes,std::span(&x,1),y,false,cuda_options::compact_pointwise);
    }
public:
    explicit ResidentPipeline(Slot& slot)
        : model(slot), arrays(slot.arrays()), input(slot.input()), output(slot.output()),
          source(arrays.empty(input.descriptor())), result(arrays.empty(output.descriptor())),
          processed(arrays.empty_host<float>(input.descriptor().rows,input.descriptor().columns,true)),
          logits(arrays.empty_host<float>(output.descriptor().rows,output.descriptor().columns,true)),
          pre(unary(arrays,AXON_OP_RELU,source,input)),
          post(unary(arrays,AXON_OP_TANH,output,result)) {}

    void staged(const Array& raw,Array& final) {
        pre.run_pinned(raw,processed);
        model.run_pinned(processed,logits);
        post.run_pinned(logits,final);
    }
    void resident(const Array& raw,Array& final) {
        pre.run_from_pinned(raw);
        model.run();
        post.run_to_pinned(final);
    }
};
} // namespace axon::bench
