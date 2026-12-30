// Fixed arrivals through a generated native model, durable record and consumer ack.
// Only private, disposable fixtures. No DSN, SQL or model supplied by the user.
#include "db_fixture.hpp"
#include "db_pg_fixture.hpp"
#include <axon/db/inference.hpp>
#include <axon/db/reader.hpp>
#include <axon/db/window.hpp>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <iostream>
#include <memory>
#include <optional>
#include <sys/resource.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace {
using namespace axon::db;
using Clock = axon::clock;
using Ns = std::chrono::nanoseconds;
using U = std::uint64_t;
using Stage = trace::Stage;
using namespace std::chrono_literals;
using std::string_view;
constexpr std::size_t cols=4;
constexpr string_view range_sql =
    "SELECT k,rev,a,b,c,d FROM samples WHERE k>=:lo AND k<:hi ORDER BY k";
constexpr string_view key_sql = "SELECT k,rev,a,b,c,d FROM samples WHERE k=:k";
constexpr std::array<string_view,6> names{"k","rev","a","b","c","d"};
U ns(Clock::duration d) { return std::chrono::duration_cast<Ns>(d).count(); }

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
struct Options {
    string_view command, route{"direct"}, baseline{"prepared"}, driver{"sqlite"};
    std::string socket;
    U rows{64}, offered{32}, period{5'000'000}, deadline{50'000'000}, burst{1}, slots{2};
    U background{}, pairs{1}, floor{};
    U interval() const { return ((offered+burst-1)/burst)*period; }
    U background_count() const { return background ? (interval()+background-1)/background : 0; }
};

Options parse(int argc, char** argv) {
    require(argc>=2, "choose plan, run or compare");
    Options o;
    o.command=argv[1];
    require(o.command=="plan" || o.command=="run" || o.command=="compare","unknown command");
    for (int i=2;i<argc;++i) {
        const string_view flag=argv[i];
        if (i==argc-1 && flag.starts_with("/tmp/axon-db.")) {
            o.socket=flag;
            break;
        }
        require(++i<argc,"missing option value");
        const string_view arg=argv[i];
        auto number=[&](U max) {
            U value{};
            auto [end, ec]=std::from_chars(arg.begin(),arg.end(),value);
            require(ec==std::errc{} && end==arg.end() && value && value<=max, "invalid limit");
            return value;
        };
        if (flag=="--driver") o.driver=arg;
        else if (flag=="--route") o.route=arg;
        else if (flag=="--baseline") o.baseline=arg;
        else if (flag=="--rows") o.rows=number(8192);
        else if (flag=="--arrivals") o.offered=number(100'000);
        else if (flag=="--period-us") o.period=number(60'000'000)*1000;
        else if (flag=="--deadline-us") o.deadline=number(120'000'000)*1000;
        else if (flag=="--background-us") o.background=number(60'000'000)*1000;
        else if (flag=="--min-background") o.floor=number(1'000'000);
        else if (flag=="--burst") o.burst=number(1024);
        else if (flag=="--slots") o.slots=number(1024);
        else if (flag=="--pairs") o.pairs=number(64);
        else throw std::invalid_argument("unknown option");
    }
    auto route=[](string_view r) {
        return r=="connect" || r=="checkout" || r=="keys" || r=="range" || r=="prepared" || r=="direct" || r=="delta";
    };
    require(route(o.route) && route(o.baseline) && (o.driver=="sqlite" || o.driver=="postgresql"),
            "unknown route or driver");
    require(o.command!="compare" || o.route!=o.baseline, "identical routes");
    require(o.command=="compare" || o.pairs==1, "pairs requires compare");
    require(!o.floor || o.background, "missing background schedule");
    const U runs = o.command=="compare" ? 2*o.pairs : 1;
    require(o.background_count()<=1'000'000 && o.rows*o.offered*runs<=64'000'000 &&
            runs*o.background_count()<=2'000'000, "fixture limit exceeded");
    if (o.command!="plan" && o.driver=="postgresql") {
        fixture::check_pg_socket(o.socket);
    } else require(o.socket.empty(),"unexpected fixture argument");
    return o;
}

float cell(U key, U column) {
    return static_cast<float>(int((key*17+column*23)%101)-50)/16.f;
}
std::int64_t rev(U key) { return 1+key%7; }

Pool setup(const Options& o, const fixture::Directory& dir, U run, PoolOptions& options) {
    options.capacity=4;
    if (o.driver=="postgresql") {
        const auto schema="path_"+std::to_string(run);
        options.dsn=fixture::pg_options(o.socket).dsn;
        Pool(options).acquire().query("CREATE SCHEMA "+schema);
        options.dsn+=" options='-csearch_path="+schema+"'";
    } else {
        options.driver=Driver::sqlite;
        options.database=(dir.root/"fixture.db").string();
        options.sqlite_wal=true;
    }
    Pool pool(options);
    ReceiptStore::create_schema(pool);
    auto c=pool.acquire();
    c.query("CREATE TABLE samples(k BIGINT PRIMARY KEY,rev BIGINT NOT NULL,"
            "a REAL NOT NULL,b REAL NOT NULL,c REAL NOT NULL,d REAL NOT NULL)");
    c.query("CREATE TABLE ingress(k BIGINT PRIMARY KEY,v REAL NOT NULL)");
    auto insert=c.prepare("INSERT INTO samples VALUES(:k,:rev,:a,:b,:c,:d)");
    std::vector<Row> rows;
    for (U k=1;k<=o.rows+o.offered;++k) {
        rows.push_back({std::int64_t(k), rev(k), cell(k,0), cell(k,1), cell(k,2), cell(k,3)});
        if (rows.size()==256) { insert.execute_batch(rows); rows.clear(); }
    }
    if (!rows.empty()) insert.execute_batch(rows);
    return pool;
}

// Synthetic oracle. Every run uses the same immutable observations and
// revision manifest. The manifest here is generated locally at known cost.
class Source {
    string_view route_;
    std::size_t rows_;
    Pool pool_;
    PoolOptions options_;
    std::optional<Connection> connection_;
    std::optional<Statement> prepared_;
    std::optional<Reader> reader_;
    std::optional<SnapshotWindow> window_;
    std::vector<RowVersion> versions_;
    std::vector<std::int64_t> keys_;

    void copy(const Result& result, std::size_t start, std::size_t rows, std::span<float> out) {
        trace::Timer timer(Stage::decode);
        require(result.rows()==int(rows) && result.columns()==6,"range shape mismatch");
        for (std::size_t i=0;i<rows;++i) {
            require(result.get<std::int64_t>(i,0)==keys_[(start+i)*2] &&
                    result.get<std::int64_t>(i,1)==keys_[(start+i)*2+1], "unexpected row key");
            for (unsigned j=0;j<cols;++j) out[(start+i)*cols+j]=result.get<float>(i,j+2);
        }
    }
public:
    Source(const Pool& pool, PoolOptions options, string_view route, std::size_t rows)
        : route_(route), rows_(rows), pool_(pool), options_(std::move(options)), versions_(rows), keys_(rows*2) {
        if (route=="direct" || route=="delta") reader_.emplace(pool, range_sql);
        else if (route=="prepared" || route=="keys")
            prepared_.emplace(pool.acquire().prepare(route=="keys" ? key_sql : range_sql));
        else if (route=="range") connection_.emplace(pool.acquire());
        if (route=="delta") window_.emplace(rows,cols);
    }
    bool load(Cycle cycle, std::span<float> x) {
        for (std::size_t i=0;i<rows_;++i) {
            const auto key=cycle.snapshot+i;
            keys_[2*i]=key;
            keys_[2*i+1]=rev(key);
            versions_[i]={keys_[2*i],keys_[2*i+1]};
        }
        auto fetch=[&](std::size_t begin, std::size_t end, std::span<float> target) {
            Bindings args{{"lo",keys_[2*begin]}, {"hi",keys_[2*(end-1)]+1}};
            if (reader_) {
                reader_->read_into({target,end-begin,cols,0,
                    std::span(keys_).subspan(begin*2,(end-begin)*2),names},args);
            } else if (route_=="keys") {
                for (std::size_t i=0;i<rows_;++i)
                    copy(prepared_->execute({{"k",keys_[2*i]}}),i,1,target);
            } else if (route_=="checkout" || route_=="connect") {
                auto holder=route_=="checkout" ? pool_ : Pool(options_);
                auto connection=holder.acquire();
                copy(connection.execute(range_sql,args),0,rows_,target);
            } else {
                copy(prepared_ ? prepared_->execute(args) : connection_->execute(range_sql,args),
                     0,rows_,target);
            }
        };
        if (window_) window_->refresh(1,versions_,x,fetch);
        else fetch(0,rows_,x);
        for (std::size_t i=0;i<x.size();++i)
            if (x[i]!=cell(cycle.snapshot+i/cols,i%cols)) return false;
        return true;
    }
};

ResultRecord encode(Cycle c, std::span<const float> output) {
    for (std::size_t i=0;i<output.size();++i)
        require(output[i]==std::max(0.f,cell(c.snapshot+i/cols,i%cols)), "output mismatch");
    const auto bytes=std::as_bytes(output);
    return {std::to_string(c.id),std::to_string(c.snapshot),Blob(bytes.begin(),bytes.end())};
}
bool consume(Cycle c, const ResultRecord& record) {
    if (record.request_id!=std::to_string(c.id) || record.snapshot!=std::to_string(c.snapshot))
        return false;
    for (std::size_t i=0;i<record.payload.size()/sizeof(float);++i) {
        float value{};
        std::memcpy(&value,record.payload.data()+i*sizeof(float),sizeof(float));
        if (value!=std::max(0.f,cell(c.snapshot+i/cols,i%cols))) return false;
    }
    return true;
}
string_view state_name(CycleState state) {
    switch (state) {
    case CycleState::consumed: return "consumed";
    case CycleState::duplicate: return "duplicate";
    case CycleState::stale: return "stale";
    case CycleState::invalid: return "invalid";
    case CycleState::expired: return "expired";
    case CycleState::cancelled: return "cancelled";
    case CycleState::rejected: return "rejected";
    case CycleState::conflict: return "conflict";
    case CycleState::uncertain: return "uncertain";
    default: return "error";
    }
}
struct Entry {
    CycleResult result{};
    string_view state{"missing"};
    U producer{}, elapsed{}, queue{};
};
struct Background {
    U delivered{}, total{};
    bool ok{true};
};

U rank(const std::vector<U>& sorted, U per_mille) {
    return sorted.empty() ? 0 : sorted[(sorted.size()*per_mille+999)/1000-1];
}

void emit_entry(const Options& o, U run, U i, const Entry& e) {
    const auto& r=e.result;
    const auto& t=r.sample;
    std::cout<<"{\"kind\":\"cycle\",\"run\":"<<run<<",\"i\":"<<i
        <<",\"arrival_ns\":"<<i/o.burst*o.period<<",\"producer_ns\":"<<e.producer
        <<",\"e2e_ns\":"<<e.elapsed<<",\"state\":\""<<e.state<<"\",\"late\":"<<(e.elapsed>=o.deadline)
        <<",\"committed\":"<<r.committed<<",\"ack\":"<<r.acknowledged
        <<",\"session_sequence\":"<<r.session_sequence<<",\"input_bytes\":"<<r.input_bytes
        <<",\"output_bytes\":"<<r.output_bytes<<",\"payload_bytes\":"<<r.payload_bytes
        <<",\"queries\":"<<t[Stage::query].calls<<",\"read_queries\":"<<r.read_queries
        <<",\"queue_ns\":"<<e.queue<<",\"pool_wait_ns\":"<<t[Stage::pool_wait].ns
        <<",\"connect_ns\":"<<t[Stage::connect].ns<<",\"reset_ns\":"<<t[Stage::reset].ns
        <<",\"query_ns\":"<<t[Stage::query].ns<<",\"read_ns\":"<<t[Stage::read].ns
        <<",\"decode_ns\":"<<t[Stage::decode].ns<<",\"infer_ns\":"<<t[Stage::inference].ns
        <<",\"record_ns\":"<<t[Stage::record].ns<<",\"consume_ns\":"<<t[Stage::consume].ns
        <<",\"ack_ns\":"<<t[Stage::ack].ns<<"}\n";
}

PathRun replay(const Options& o, string_view route, U run, U trace_id) {
    fixture::Directory dir;
    const auto model=dir.model(o.rows);
    PoolOptions options;
    auto pool=setup(o,dir,run,options);
    const auto start=Clock::now();
    trace::Sample setup_stats;
    auto prepare=[&] {
        trace::Scope scope(setup_stats);
        auto source=std::make_shared<Source>(pool,options,route,o.rows);
        PipelineSpec spec{
            .sink=pool, .model=model,
            .load=[source](Cycle c, std::span<float> x) { return source->load(c,x); },
            .current=[&](Cycle c) { return c.state==1 && c.snapshot && c.snapshot<=o.offered; },
            .encode=encode,
            .consume=[&](Cycle c,const ResultRecord& r) {
                return r.payload.size()==o.rows*cols*sizeof(float) && consume(c,r);
            },
            .goal={.warmup=2,.samples=8,.expected_calls=o.offered}
        };
        return InferencePipeline::prepare_fixed(std::move(spec),{.slots=o.slots});
    };
    auto pipeline=prepare();
    auto warm=pipeline.try_submit_at(Clock::now(),axon::context::for_timeout(5s),
                                     {o.offered+1,o.offered,1});
    require(warm.has_value(),"warmup submission");
    for (;;) {
        auto done=pipeline.try_take();
        if (done) {
            require(done->ticket==*warm && done->outcome && done->outcome->state==CycleState::consumed,
                    "warmup parity check failed");
            break;
        }
        require(done.error()==axon::status::busy,"warmup failed");
        std::this_thread::sleep_for(50us);
    }
    auto prepare_ns=ns(Clock::now()-start);
    std::vector<Entry> entries(o.offered);
    std::vector<U> positions(o.slots);
    std::vector<axon::task::SlotTicket> tickets(o.slots);
    U pending=0;
    Background bg;
    std::optional<Statement> insert;
    if (o.background) insert.emplace(pool.acquire().prepare("INSERT INTO ingress VALUES(:k,:v)"));
    const auto epoch=Clock::now()+3ms;
    const auto end=epoch+Ns(o.interval());
    std::jthread writer;
    if (insert) writer=std::jthread([&] {
        try {
            for (U i=0;i<o.background_count();++i) {
                std::this_thread::sleep_until(epoch+Ns(i*o.background));
                if (Clock::now()>=end) break;
                auto r=insert->execute({{"k",std::int64_t(i)},{"v",cell(i,0)}});
                if (r.affected()!=1) { bg.ok=false; return; }
                ++bg.total;
                if (Clock::now()<end) ++bg.delivered;
            }
        } catch (...) { bg.ok=false; }
    });
    auto collect=[&] {
        while (pending) {
            auto done=pipeline.try_take();
            if (!done) {
                require(done.error()==axon::status::busy,"collector unavailable");
                break;
            }
            const auto pos=done->ticket.index;
            require(pos<positions.size() && tickets[pos]==done->ticket, "ticket generation mismatch");
            const auto i=positions[pos];
            auto& e=entries[i];
            --pending;
            e.queue=done->queue_ns;
            if (done->outcome) {
                e.result=*done->outcome;
                require(e.result.request.id==i+1 && e.result.request.snapshot==i+1,"cycle mismatch");
                e.state=state_name(e.result.state);
                e.elapsed=ns(e.result.finished-e.result.arrival);
            } else {
                e.state=done->outcome.error().reason==axon::status::expired ? "expired" : "error";
                e.elapsed=ns(Clock::now()-epoch)-i/o.burst*o.period;
            }
        }
    };
    for (U i=0;i<o.offered;++i) {
        const auto release=epoch+Ns(i/o.burst*o.period);
        if (i%o.burst==0) {
            std::this_thread::sleep_until(release);
            collect();
        }
        auto& e=entries[i];
        e.producer=ns(Clock::now()-release);
        auto ticket=pipeline.try_submit_at(release,{release+Ns(o.deadline)},{i+1,i+1,1});
        if (!ticket) {
            e.elapsed=ns(Clock::now()-release);
            e.state=ticket.error().reason==axon::status::busy ? "busy" :
                    ticket.error().reason==axon::status::expired ? "expired" : "rejected";
            continue;
        }
        ++pending;
        tickets[ticket->index]=*ticket;
        positions[ticket->index]=i;
    }
    while (pending) {
        collect();
        if (pending) std::this_thread::sleep_for(50us);
    }
    const auto total_ns=ns(Clock::now()-start);
    if (writer.joinable()) writer.join();

    std::cout<<"{\"kind\":\"start\",\"run\":"<<run<<",\"driver\":\""<<o.driver
        <<"\",\"route\":\""<<route<<"\",\"rows\":"<<o.rows<<",\"offered\":"<<o.offered
        <<",\"period_ns\":"<<o.period<<",\"deadline_ns\":"<<o.deadline
        <<",\"burst\":"<<o.burst<<",\"slots\":"<<o.slots<<",\"interval_ns\":"<<o.interval()
        <<",\"background_offered\":"<<o.background_count()<<",\"background_period_ns\":"<<o.background
        <<",\"prepare_ns\":"<<prepare_ns<<",\"source_pool_wait_ns\":"<<setup_stats[Stage::pool_wait].ns
        <<",\"source_connect_ns\":"<<setup_stats[Stage::connect].ns
        <<",\"source_prepare_ns\":"<<setup_stats[Stage::prepare].ns<<"}\n";

    U delivered=0, committed=1, acknowledged=1;
    bool verified=bg.ok;
    std::vector<U> completed;
    for (U i=0;i<entries.size();++i) {
        const auto& e=entries[i];
        emit_entry(o,run,i,e);
        committed+=e.result.committed;
        acknowledged+=e.result.acknowledged;
        if (e.state=="consumed") {
            verified &= e.result.committed && e.result.acknowledged &&
                        e.result.read_queries+3==e.result.sample[Stage::query].calls;
            completed.push_back(e.elapsed);
            delivered+=e.elapsed<o.deadline;
        } else if (e.state!="busy" && e.state!="expired" && e.state!="rejected") verified=false;
    }
    auto audit=pool.acquire();
    auto totals=audit.query("SELECT COUNT(*),SUM(consumed) FROM axon_result_receipts_v1");
    verified &= totals.get<U>(0,0)==committed && totals.get<U>(0,1)==acknowledged &&
                audit.query("SELECT COUNT(*) FROM ingress").get<U>(0,0)==bg.total;
    std::ranges::sort(completed);
    rusage usage{};
    getrusage(RUSAGE_SELF,&usage);
    std::cout<<"{\"kind\":\"summary\",\"run\":"<<run<<",\"delivered\":"<<delivered
        <<",\"background_delivered\":"<<bg.delivered<<",\"background_committed\":"<<bg.total
        <<",\"p50_ns\":"<<rank(completed,500)<<",\"p95_ns\":"<<rank(completed,950)
        <<",\"p99_ns\":"<<rank(completed,990)<<",\"p999_ns\":"<<rank(completed,999)
        <<",\"max_ns\":"<<rank(completed,1000)<<",\"verified\":"<<verified
        <<",\"prepare_to_drain_ns\":"<<total_ns<<",\"process_peak_rss_kib\":"<<usage.ru_maxrss<<"}\n";
    return {run,trace_id,o.offered,delivered,rank(completed,990),rank(completed,1000),
            o.background_count(),bg.delivered,o.interval(),verified};
}

int run(const Options& o) {
    std::cout<<std::boolalpha;
    if (o.command=="plan") {
        std::cout<<"{\"kind\":\"plan\",\"driver\":\""<<o.driver<<"\",\"route\":\""<<o.route
            <<"\",\"baseline\":\""<<o.baseline<<"\",\"rows\":"<<o.rows<<",\"offered\":"<<o.offered
            <<",\"burst\":"<<o.burst<<",\"slots\":"<<o.slots<<",\"deadline_ns\":"<<o.deadline
            <<",\"period_ns\":"<<o.period<<",\"interval_ns\":"<<o.interval()
            <<",\"background_offered\":"<<o.background_count()<<"}\n";
        return 0;
    }
    if (o.command=="run") {
        const auto r=replay(o,o.route,1,1);
        return r.verified && r.background_consumed*1'000'000'000ULL/r.interval_ns>=o.floor ? 0 : 1;
    }
    bool verified=true;
    for (U i=0;i<o.pairs;++i) {
        const bool reverse=i%2;
        auto first=replay(o,reverse ? o.route : o.baseline,2*i+1,i+1);
        auto second=replay(o,reverse ? o.baseline : o.route,2*i+2,i+1);
        for (const auto& r : {first,second})
            verified &= r.verified && r.background_consumed*1'000'000'000ULL/r.interval_ns>=o.floor;
    }

    return verified ? 0 : 1;
}
} // namespace

int main(int argc, char** argv) {
    if (argc==2 && string_view(argv[1])=="--help") {
        std::cout<<"axon_db_path_profile plan|run|compare [--driver sqlite|postgresql] "
            "[--route connect|checkout|keys|range|prepared|direct|delta] [--baseline prepared] [--pairs N] "
            "[--rows N] [--arrivals N] [--period-us N] [--deadline-us N] [--burst N] "
            "[--slots N] [--background-us N] [--min-background N]\n";
        return 0;
    }
    try { return run(parse(argc,argv)); }
    catch (const Error& e) {
        std::cerr<<"isolated DB error category "<<int(e.code)<<"\n";
    } catch (const std::invalid_argument& e) {
        std::cerr<<"fixture rejected: "<<e.what()<<"\n";
    } catch (...) { std::cerr<<"fixture failed\n"; }
    return 1;
}
