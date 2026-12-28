// A bounded FP32 worker on an authenticated, caller-owned stdio session.
// No listener, discovery, credential, background service or implicit retry.
#include <axon/fabric_resident.hpp>
#include <axon/heterogeneous.hpp>
#include <axon/abi/numeric.h>
#include "cuda_engine.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <iostream>
#include <mutex>
#include <sstream>
#include <source_location>
#include <thread>
#include <sys/resource.h>

namespace {
using namespace axon::fabric;
using namespace axon::hetero;
using namespace std;
using Clock=chrono::steady_clock;
using Engine=axon::detail::CudaEngine;
using Bytes=span<const byte>;
constexpr size_t max_frame=4u<<20;
static_assert(endian::native==endian::little && sizeof(float)==4);
void check(bool valid,source_location loc=source_location::current()) {
    if (!valid) throw runtime_error("fabric contract rejected at line "+to_string(loc.line()));
}
uint64_t ns(Clock::time_point start) {
    return chrono::duration_cast<chrono::nanoseconds>(Clock::now()-start).count();
}
template<class... T> void fields(istream& in,T&... vals) {
    string extra;
    check(bool((in >> ... >> vals)) && !(in>>extra));
}
void receive(void* p,size_t n) {
    check(n && n<=16u<<20 && bool(cin.read(static_cast<char*>(p),n)));
}
void send(Bytes data) {
    cout.write(reinterpret_cast<const char*>(data.data()),data.size());
    check(bool(cout.flush()));
}
struct Work {
    vector<unique_ptr<RowPlan>> lanes;
    size_t chunk{};
    mutex lock;
    condition_variable ready,done;
    unsigned epoch{},pending{};
    bool stop{};
    const float* x{};
    size_t inputs{};
    float* y{};
    exception_ptr error;
    vector<thread> threads;
    void worker(unsigned i) {
        unsigned last=0;
        unique_lock g(lock);
        for (;;) {
            ready.wait(g,[&] {return stop || last!=epoch;});
            if (stop) return;
            last=epoch;
            g.unlock();
            exception_ptr failure;
            try { lanes[i]->execute<float>({x,inputs},{y+chunk*i,chunk}); }
            catch (...) {failure=current_exception();}
            g.lock();
            if (failure) error=failure;
            if (!--pending) done.notify_one();
        }
    }
    void close() {
        { lock_guard g(lock); stop=true; }
        ready.notify_all();
        for(auto& t:threads) t.join();
    }
    ~Work() { close(); }
    Work(Product s, Bytes weights, string_view name, RowEngine& gpu, bool enabled) {
        const bool cpu=name.starts_with("cpu") || name.starts_with("blas");
        const auto count=cpu ? unsigned(name.back()-'0'):1u;
        check(cpu ? ((count==1 || count==2 || count==4) && s.rows%count==0 &&
               (name=="cpu"+to_string(count) || name=="blas"+to_string(count))) :
              (enabled && (name=="dma" || name=="mapped" || name=="lt" || name=="gdr")));
        s.rows/=count;
        chunk=s.rows*s.columns;
        const size_t bytes=s.rows*s.inner*sizeof(float);
        Placement placement{cpu?s.rows:0, name=="mapped" ? Exchange::mapped :
            name=="gdr"?Exchange::gdr:Exchange::dma,{}, name=="lt",
            name.starts_with("blas") ? unsigned(AXON_NUMERIC_OPENBLAS):unsigned(AXON_NUMERIC_AXON)};
        for(unsigned i=0;i<count;++i) {
            auto w=weights.subspan(i*bytes,bytes);
            if (cpu) lanes.emplace_back(make_unique<RowPlan>(RowEngine{},s,placement,w));
            else lanes.emplace_back(make_unique<RowPlan>(gpu,s,placement,w));
        }
        threads.reserve(count-1);
        try {
            for (unsigned i=1;i<count;++i) threads.emplace_back([this,i]{worker(i);});
        } catch (...) {close();throw;}
    }
    Run run(span<const float> in,span<float> out) {
        if (threads.empty()) return lanes.front()->execute<float>(in,out);
        {
            lock_guard g(lock);
            x=in.data();inputs=in.size();y=out.data();
            pending=threads.size();error={};++epoch;
        }
        ready.notify_all();
        exception_ptr failed;
        try {lanes.front()->execute<float>(in,out.first(chunk));}
        catch (...) {failed=current_exception();}
        unique_lock g(lock);
        done.wait(g,[&]{return !pending;});
        if (failed) rethrow_exception(failed);
        if (error) rethrow_exception(error);
        return {};
    }
};

// Source is resident in host memory or on a device. All endpoint accesses are
// fenced before byte validation, sending a reply or returning a borrowed slot.
class ExchangeSlots {
    shared_ptr<Engine> engine;
    ResidentStore cache;
    ObjectKey src{},dst{};
    shared_ptr<void> transfer;
    vector<byte> host;
    size_t bytes;
    byte* staging() {return engine?static_cast<byte*>(transfer.get()):host.data();}
public:
    ExchangeSlots(shared_ptr<Engine> device,size_t n,unsigned seed):
        engine(move(device)),cache({},engine),bytes(n) {
        check(n && n%4==0 && n<=max_frame);
        if(engine) transfer=engine->allocate(n,true); else host.resize(n);
        vector<byte> initial(n);
        for(size_t i=0;i<n;++i) initial[i]=byte((seed+i*17+i/127)&255);
        const ObjectSpec spec{1,1,n/4,1,32,true,bool(engine),payload_checksum(initial)};
        auto a=cache.submit(spec,initial);
        fill(initial.begin(),initial.end(),byte{});
        auto b=cache.submit({2,1,n/4,1,32,false,bool(engine),payload_checksum(initial)},initial);
        src=a.wait();dst=b.wait();
    }
    void describe() const {
        cout<<"key "<<dst.id<<' '<<dst.generation<<' '<<dst.version<<' '<<dst.checksum<<endl;
    }
    void patch(istream& in) {
        ObjectKey expected{};
        size_t offset,n;
        uint64_t checksum;
        fields(in,expected.id,expected.generation,expected.version,expected.checksum,offset,n,checksum);
        check(n && n%4==0 && offset%4==0 && offset<=bytes && n<=bytes-offset);
        receive(staging(),n);
        if (expected!=dst) {cout<<"stale"<<endl;return;}
        if (payload_checksum({staging(),n})!=checksum) {cout<<"corrupt"<<endl;return;}
        const auto before=cache.info(dst).traffic;
        dst=cache.update(expected,offset,{staging(),n},checksum);
        auto lease=cache.read(dst);
        // A real device consumer forces publication of exactly the dirty range.
        // The separate full readback below is diagnostic traffic.
        if (engine) {
            const void* gpu=lease.device();
            engine->copy(staging(),gpu,bytes,axon::detail::Transfer::d2h,false);
        } else memcpy(staging(),lease.host(),bytes);
        lease.finish(true);
        check(payload_checksum({staging(),bytes})==dst.checksum);
        const auto after=cache.info(dst).traffic;
        cout<<"patched "<<dst.version<<' '<<dst.checksum<<' '
            <<(after.h2d_bytes-before.h2d_bytes)<<' '<<(engine?bytes:0)<<endl;
    }
    void pull(unsigned id) {
        auto t=Clock::now();
        auto lease=cache.read(src);
        if (engine) engine->copy(staging(),lease.device(),bytes,axon::detail::Transfer::d2h,false);
        else memcpy(staging(),lease.host(),bytes);
        lease.finish(true);
        const auto duration=ns(t);
        auto body=Bytes{staging(),bytes};
        check(payload_checksum(body)==src.checksum);
        cout<<"data "<<id<<' '<<src.checksum<<' '<<duration<<' '<<(engine?bytes:0)<<'\n';
        send(body);
    }
    void push(unsigned id,uint64_t expected) {
        receive(staging(),bytes);
        const Bytes body{staging(),bytes};
        check(payload_checksum(body)==expected);
        auto t=Clock::now();
        if(engine) {
            auto update=cache.write_device(dst,0,bytes);
            engine->copy(update.data(),staging(),bytes,axon::detail::Transfer::h2d,false);
            dst=update.commit(); // includes fenced validation readback
        } else dst=cache.update(dst,0,body,expected);
        auto duration=ns(t);
        check(dst.checksum==expected);
        cout<<"stored "<<id<<' '<<dst.checksum<<' '<<dst.version<<' '<<duration<<' '
            <<(engine?bytes:0)<<' '<<(engine?bytes:0)<<endl;
    }
};

struct Worker {
    bool gpu;
    RowEngine engine;
    shared_ptr<Engine> dma;
    RequestJournal requests{4,16u<<20};
    ResidentStore store;
    ObjectKey key{};
    Product s{};
    size_t first{};
    vector<float> x,y;
    unique_ptr<Work> active;
    struct Saved {
        unique_ptr<Work> work;
        size_t offset;
        ObjectKey key;
        Product shape;
        vector<float> input,output;
    };
    array<Saved,4> plans{};
    unique_ptr<ExchangeSlots> exchange;
    explicit Worker(bool enabled)
        :gpu(enabled),engine(Resources{enabled?0:-1,enabled,65536,{256u<<20,256u<<20,192u<<20,512u<<20}}) {
#ifdef AXON_HAS_CUDA
        if (gpu) dma=axon::detail::make_cuda_engine({.device=0});
#endif
        check(!gpu || dma);
    }
    void load(istream& in) {
        uint64_t object,checksum;
        fields(in,object,first,s.rows,s.inner,s.columns,checksum);
        s.bits=32;
        check(s.rows && s.rows<=65536 && first<=65536-s.rows && s.inner && s.inner<=1024 &&
              s.columns && s.columns<=256 && s.rows*s.inner<=(4u<<20) && s.rows*s.columns<=max_frame/4);
        active.reset();
        if (key.id) store.release(key);
        vector<float> w(s.rows*s.inner);
        receive(w.data(),w.size()*4);
        auto start=Clock::now();
        key=store.put({object,1,s.rows,s.inner,32,true,false,checksum},as_bytes(span(w)));
        x.resize(s.inner*s.columns); y.resize(s.rows*s.columns);
        cout<<"loaded "<<key.id<<' '<<key.generation<<' '<<key.version<<' '<<key.checksum<<' '<<ns(start)<<endl;
    }
    void prepare(istream& in) {
        string name;fields(in,name);
        auto lease=store.read(key);
        active.reset();
        auto t=Clock::now();
        active=make_unique<Work>(s,Bytes{static_cast<const byte*>(lease.host()),s.rows*s.inner*4},name,engine,gpu);
        auto setup=ns(t);
        const auto& plan=active->lanes[0];
        if ((name=="mapped" && plan->actual().exchange!=Exchange::mapped) ||
            (name=="gdr" && plan->actual().exchange!=Exchange::gdr)) {
            active.reset();cout<<"unavailable"<<endl;return;
        }
        auto mem=plan->storage();
        cout<<"plan "<<name<<' '<<setup<<' '<<plan->cpu_kernel()<<' '<<mem.weight_upload
            <<' '<<mem.physical*active->lanes.size()<<' '<<mem.device<<endl;
    }
    void sample(istream& in) {
        unsigned count; fields(in,count);check(active && count && count<=96);
        vector<uint64_t> samples(count);
        receive(x.data(),x.size()*4);
        active->run(x,y);
        for(auto& cost:samples) {
            auto start=Clock::now();active->run(x,y);cost=ns(start);
        }
        cout<<"sample";
        for(auto v:samples) cout<<' '<<v;
        cout<<' '<<payload_checksum(as_bytes(span(y)))<<'\n';
        send(as_bytes(span(y)));
    }
    void answer(RequestId id,JournalEntry e,uint64_t compute,Run stats) {
        check(e.state==RequestState::completed && e.result);
        cout<<"result "<<id.id<<' '<<id.lease<<' '<<e.result->size()<<' '<<payload_checksum(*e.result)
            <<' '<<compute<<' '<<stats.h2d<<' '<<stats.d2h<<' '<<stats.local<<' '<<stats.gdr
            <<' '<<stats.mapped<<'\n';
        send(*e.result);
    }
    void save(istream& in) {
        unsigned slot;
        fields(in,slot);
        check(slot<plans.size() && active && !plans[slot].work);
        auto& p=plans[slot];
        p.work=move(active);
        p.offset=first;p.key=key;p.shape=s;
        p.input.resize(x.size());p.output.resize(y.size());
        cout<<"saved "<<slot<<endl;
    }
    void run(istream& in) {
        RequestId id{};ObjectKey target{};size_t offset;uint64_t expected;
        unsigned slot;
        fields(in,slot,id.id,id.lease,target.id,target.generation,target.version,target.checksum,offset,expected);
        check(slot<plans.size());
        auto& p=plans[slot];
        check(p.work && p.key==target && p.offset==offset);
        receive(p.input.data(),p.input.size()*4);
        check(payload_checksum(as_bytes(span(p.input)))==expected);
        const array<uint64_t,7> fp{slot,target.id,target.generation,target.version,target.checksum,offset,expected};
        auto entry=requests.begin(id,payload_checksum(as_bytes(span(fp))));
        if (entry.state!=RequestState::accepted) {answer(id,entry,0,{});return;}
        Run counters{};
        uint64_t compute{};
        try {
            auto start=Clock::now();
            counters=p.work->run(p.input,p.output);compute=ns(start);
            entry=requests.complete(id,as_bytes(span(p.output)));
        } catch (...) {requests.fail(id);throw;}
        answer(id,entry,compute,counters);
    }
    void serve() {
        array<char,513> line{};
        for (;;) {
            cin.getline(line.data(),line.size());
            check(bool(cin) && !cin.eof() && cin.gcount()>1 && cin.gcount()<=512 &&
                  strlen(line.data())==size_t(cin.gcount()-1));
            istringstream input(line.data());
            string command;input>>command;
            if(command=="load") load(input);
            else if(command=="plan") prepare(input);
            else if(command=="sample") sample(input);
            else if(command=="save") save(input);
            else if(command=="run") run(input);
            else if(command=="lookup" || command=="ack") {
                RequestId id{};fields(input,id.id,id.lease);
                if(command=="lookup") answer(id,requests.lookup(id),0,{});
                else {requests.ack(id);cout<<"ack "<<id.id<<endl;}
            } else if(command=="slots") {
                size_t n;unsigned seed,device;fields(input,n,seed,device);
                check(device<=unsigned(gpu));
                exchange.reset();
                auto start=Clock::now();
                exchange=make_unique<ExchangeSlots>(device?dma:nullptr,n,seed);
                cout<<"ready "<<ns(start)<<endl;
            } else if(command=="key" || command=="patch") {
                check(bool(exchange));
                if(command=="key") exchange->describe();
                else exchange->patch(input);
            } else if(command=="pull") {
                unsigned id;fields(input,id);check(bool(exchange));exchange->pull(id);
            } else if(command=="push") {
                unsigned id;uint64_t crc;fields(input,id,crc);check(bool(exchange));exchange->push(id,crc);
            } else if(command=="quit") {
                string extra;check(!(input>>extra));
                rusage r{};check(!getrusage(RUSAGE_SELF,&r));
                cout<<"closed "<<r.ru_maxrss<<endl;return;
            } else check(false);
        }
    }
};
} // namespace

int main(int argc,char** argv) try {
    if (argc==2 && string_view(argv[1])=="--self-test") {
        Worker host(false);
        vector<float> w(256*8,2),x(8,3),y(256);
        Work task({256,8,1,32},as_bytes(span(w)),"cpu4",host.engine,false);
        for(int i=0;i<25;++i) {
            task.run(x,y);
            check(ranges::all_of(y,[](float v){return v==48;}));
        }
        return 0;
    }
    check(argc==2 && (string_view(argv[1])=="--cpu" || string_view(argv[1])=="--gpu"));
    const auto start=Clock::now();
    Worker service(string_view(argv[1])=="--gpu");
    cout<<"axon-fabric-1 "<<service.gpu<<' '<<service.engine.mapped()<<' '<<ns(start)<<endl;
    service.serve();
} catch (const exception& e) {
    cerr<<"fabric worker failed: "<<e.what()<<'\n';return 1;
}
