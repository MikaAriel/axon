#include "inference_session_detail.hpp"
#include <openssl/sha.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <fstream>
#include <iostream>
#include <source_location>
#include <sys/stat.h>
#include <unistd.h>

namespace {
using namespace axon::inference::detail;
namespace fs=std::filesystem;

void check(bool ok, std::source_location line=std::source_location::current()) {
    if (!ok) throw std::runtime_error("profile test line "+std::to_string(line.line()));
}

void rejects(auto function) {
    try { function(); }
    catch (const std::invalid_argument&) { return; }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("accepted invalid profile");
}

struct Scratch {
    fs::path path;
    Scratch() {
        auto pattern=(fs::temp_directory_path()/"axon-profile-XXXXXX").string();
        check(mkdtemp(pattern.data()));
        path=pattern;
        check(!chmod(path.c_str(),0700));
    }
    ~Scratch() { std::error_code ec; fs::remove_all(path,ec); }
};

void write(const fs::path& path,const std::string& data) {
    std::ofstream out(path);
    out << data;
    out.close();
    check(bool(out) && !chmod(path.c_str(),0600));
}
std::string read(const fs::path& path) {
    std::ifstream in(path);
    return {std::istreambuf_iterator<char>(in),{}};
}

// Recompute the checksum on a synthetic fixture to exercise age and
// measurement validation independently of accidental corruption detection.
std::string sign(std::string body) {
    std::array<unsigned char,SHA256_DIGEST_LENGTH> hash{};
    check(SHA256(reinterpret_cast<const unsigned char*>(body.data()),body.size(),hash.data()));
    for (auto v : hash) {
        constexpr char hex[]="0123456789abcdef";
        body+=hex[v>>4];
        body+=hex[v&15];
    }
    return body+'\n';
}

void test() {
    // Same measurements, different calibration counts. Only the application
    // horizon should change the setup trade-off.
    using axon::inference::Goal;
    const Window control{.p50=80'000,.p99=100'000,.setup=1'000'000};
    const Window trial{.p50=20'000,.p99=30'000,.setup=20'000'000};
    for (auto count:{2u,128u,4096u}) {
        Goal g{.samples=count};
        check(!prefer(g,{trial,trial},{control,control}));
        g.expected_calls=1000;
        check(prefer(g,{trial,trial},{control,control}));
        g.expected_calls=INT64_MAX;
        check(prefer(g,{trial,trial},{control,control}));
    }
    const Saved reference{"cpu",80'000,100'000,100'000};
    const Window slow{.p50=100'000,.p99=125'001};
    check(!drifted(reference,{slow,control}));
    check(drifted(reference,{slow,slow}));
    Binding b{std::string(64,'a'),{3,5},128,"solo","cpu","native","v1","local"};
    const auto key=workload_key(b);
    check(key=="b0d738e82c82c1ebe8c01ee89192a8b4ab23eb74ae4ae12c74b18c585378bc2a");
    b.calls++;
    const auto other=workload_key(b);
    check(other!=key);
    b.driver=" UnkNown ";
    rejects([&]{ (void)workload_key(b); });

    Scratch temp;
    const auto path=temp.path/(key+".inference");
    const auto python=temp.path/(key+".json");
    const Saved row{"cpu-queue_1",10,13,20,1,23};
    const Saved alt{"direct",30,40,60,0,0};
    std::string reason;
    auto miss=[&](auto why, unsigned ttl=300) {
        check(!read_profile(temp.path,key,ttl,reason) && reason==why);
    };
    auto save=[&](const Saved& value) { save_profile(temp.path,key,300,value); };
    write(python,"separate");
    miss("miss");
    save(row);
    check(read(python)=="separate");
    struct stat st{};
    check(!stat(path.c_str(),&st) && (st.st_mode&07777)==0600);
    auto result=read_profile(temp.path,key,300,reason);
    check(result && reason=="hit" && result->name==row.name && result->p50_ns==10 &&
          result->p99_ns==13 && result->max_ns==20 && result->misses==1 && result->admission_ns==23);
    miss("invalid",0);
    miss("invalid",604801);
    rejects([&]{ save_profile(temp.path,key,0,row); });
    rejects([&]{ save_profile(temp.path,"../escape",300,row); });
    rejects([&]{ save({"../escape",2,3,4,0,0}); });
    rejects([&]{ save({"candidate",3,2,4,0,0}); });
    rejects([&]{ save({"candidate",2,3,1,0,0}); });
    rejects([&]{ save({"candidate",1,2,3,0,UINT64_MAX}); });
    const auto raw=read(path);
    const auto header=raw.substr(0,raw.find('\n')+1);
    const auto time=std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    auto fake=[&](auto stamp,auto ttl,std::string measures="candidate 1 2 3 0 0") {
        write(path,sign(header+std::to_string(stamp)+" "+std::to_string(ttl)+"\n"+measures+"\n"));
    };
    fake(time-20,300);
    miss("expired",5);
    fake(time-20,5);
    miss("expired");
    fake(time+3600,300);
    miss("expired");
    fake(time,604801);
    miss("invalid");
    fake(time,300,"candidate 01 2 3 0 0");
    miss("invalid");
    fake(time,300,"candidate 9 2 3 0 0");
    miss("invalid");
    write(path,raw.substr(0,raw.size()-1));
    miss("invalid");
    write(path,raw+"trailing");
    miss("invalid");
    write(path,std::string(513,'x'));
    miss("invalid");
    auto damaged=raw;
    damaged[damaged.size()-2]^=1;
    write(path,damaged);
    miss("invalid");
    write(path,raw);
    write(temp.path/(other+".inference"),raw);
    check(!read_profile(temp.path,other,300,reason) && reason=="invalid");

    check(!chmod(path.c_str(),0644));
    miss("untrusted");
    rejects([&]{ save(row); });
    check(!chmod(path.c_str(),0600));
    const auto link=temp.path/"hard";
    fs::create_hard_link(path,link);
    miss("untrusted");
    rejects([&]{ save(row); });
    fs::remove(path);
    fs::create_symlink(link,path);
    miss("untrusted");
    rejects([&]{ save(row); });
    check(read(link)==raw);
    fs::remove(path);
    check(!mkfifo(path.c_str(),0600));
    miss("untrusted");
    rejects([&]{ save(row); });
    fs::remove(path);
    check(!chmod(temp.path.c_str(),0755));
    miss("untrusted");
    rejects([&]{ save(row); });
    check(!chmod(temp.path.c_str(),0700));
    const auto alias=temp.path/"alias";
    fs::create_directory_symlink(temp.path,alias);
    rejects([&]{ save_profile(alias,key,300,row); });
    rejects([&]{ save_profile(temp.path/"absent",key,300,row); });
    save(row);
    check(!read_profile(alias,key,300,reason) && reason=="untrusted");

    // Readers see one generation, including when two independent writers race.
    std::jthread writer([&]{ for (int i=0; i<4; ++i) save(alt); });
    std::jthread second([&]{ for (int i=0; i<4; ++i) save(row); });
    for (int i=0; i<100; ++i) {
        auto value=read_profile(temp.path,key,300,reason);
        check(value && reason=="hit");
        check((value->name==row.name && value->max_ns==20) ||
              (value->name==alt.name && value->max_ns==60));
    }
    writer.join();
    second.join();
    // The private scheduled record must match the actual number of
    // arrivals over every holdout and confirmation, including partial bursts.
    axon::inference::Goal g{.mode=axon::inference::Mode::strict,.deadline_ns=100,
        .period_ns=200,.samples=5,.background=true,.profiles=temp.path,.burst=2,
        .background_period_ns=300};
    Qualification q{{"cpu-q2",10,13,20,0,23},15,3,600,2};
    auto previous=[&] {
        return read_qualification(g,key,reason,axon::clock::time_point::max());
    };
    check(!previous() && reason=="miss");
    {
        QualificationWriter pending(g,key);
        rejects([&] { QualificationWriter conflicting(g,key); });
        for (auto field : {&Qualification::arrivals,&Qualification::windows,
                           &Qualification::horizon_ns,&Qualification::background_min}) {
            auto short_run=q;
            --(short_run.*field);
            rejects([&] { publish_qualification(g,key,short_run); });
        }
        for (auto field : {&Saved::misses,&Saved::max_ns,&Saved::admission_ns}) {
            auto invalid=q;
            invalid.route.*field=g.deadline_ns;
            rejects([&] { publish_qualification(g,key,invalid); });
        }
        auto expires=publish_qualification(g,key,q);
        auto admitted=previous();
        check(admitted && admitted->expires==expires && admitted->route==q.route);
    }
    // A failed second campaign leaves no active qualification, even if a
    // valid ordinary hint exists under the same workload key.
    { QualificationWriter aborted(g,key); }
    check(!previous() && reason=="miss");
    fs::create_symlink(path,temp.path/(key+".qualified"));
    check(!previous() && reason=="untrusted");
    rejects([&] { QualificationWriter unsafe(g,key); });
    check(read_profile(temp.path,key,300,reason).has_value());
    for (const auto& e : fs::directory_iterator(temp.path))
        check(!e.path().filename().string().starts_with(".inference-"));
}

template<class T> T number(std::string_view arg) {
    T n{};
    auto [end,ec]=std::from_chars(arg.data(),arg.data()+arg.size(),n);
    check(ec==std::errc{} && end==arg.data()+arg.size());
    return n;
}
} // namespace

int main(int argc,char** argv) try {
    if (argc==1) test();
    else {
        check(argc==11 && std::string_view(argv[1])=="--key");
        std::cout << workload_key({argv[2],{number<std::size_t>(argv[3]),number<std::size_t>(argv[4])},
                                   number<std::uint64_t>(argv[5]),argv[6],argv[7],argv[8],argv[9],argv[10]})
                  << '\n';
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
