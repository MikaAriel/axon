#include "inference_session_detail.hpp"

#include <openssl/rand.h>
#include <openssl/sha.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <fcntl.h>
#include <locale>
#include <sstream>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <thread>
#include <utility>

namespace axon::inference::detail {
namespace {
constexpr unsigned max_ttl=7*86400;
constexpr std::size_t max_bytes=512;
constexpr std::string_view schema="AXON-inference/1";
constexpr std::string_view hex="0123456789abcdef";

std::string encode_hex(std::span<const unsigned char> bytes) {
    std::string result;
    result.reserve(2*bytes.size());
    for (auto c : bytes) {
        result+=hex[c>>4];
        result+=hex[c&15];
    }
    return result;
}

std::string digest(std::string_view text) {
    std::array<unsigned char,SHA256_DIGEST_LENGTH> hash;
    if (!SHA256(reinterpret_cast<const unsigned char*>(text.data()),text.size(),hash.data()))
        throw std::runtime_error("cannot hash inference profile");
    return encode_hex(hash);
}

bool valid_hash(std::string_view s) {
    return s.size()==64 && s.find_first_not_of(hex)==s.npos;
}

// Match axon_execution.digest's compact JSON representation on printable
// ASCII identities. Validate the stripped label but hash the original bytes.
std::string label(std::string_view s) {
    if (s.empty() || s.size()>512) throw std::invalid_argument("invalid adaptive label length");
    std::string folded, quoted="\"";
    for (unsigned char c : s) {
        if (c<32 || c>126) throw std::invalid_argument("expected printable ASCII identity");
        folded+=char(c>='A' && c<='Z' ? c+32 : c);
        if (c=='"' || c=='\\') quoted+='\\';
        quoted+=char(c);
    }
    auto start=folded.find_first_not_of(' ');
    if (start==s.npos) throw std::invalid_argument("empty adaptive identity");
    auto token=folded.substr(start,folded.find_last_not_of(' ')-start+1);
    if (token=="unknown" || token=="n/a" || token=="none")
        throw std::invalid_argument("missing adaptive identity");
    return quoted+'"';
}

bool valid(const Saved& row) {
    return !row.name.empty() && row.name.size()<=60 &&
        std::ranges::all_of(row.name,[](char c) {
            return (c>='a' && c<='z') || (c>='A' && c<='Z') || (c>='0' && c<='9') || c=='_' || c=='-';
        }) && row.p50_ns && row.p50_ns<=row.p99_ns && row.p99_ns<=row.max_ns &&
        std::max({row.max_ns,row.misses,row.admission_ns})<=INT64_MAX;
}

std::int64_t now() {
    using namespace std::chrono;
    return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

// This file is a private preparation hint. It is deliberately separate from
// Python's .json train/holdout receipts, which have stronger requirements.
std::string encode(const std::string& key, std::int64_t created, unsigned ttl, const Saved& row) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << schema << ' ' << key << '\n' << created << ' ' << ttl << '\n'
        << row.name << ' ' << row.p50_ns << ' ' << row.p99_ns << ' ' << row.max_ns
        << ' ' << row.misses << ' ' << row.admission_ns << '\n';
    auto body=out.str();
    return body+digest(body)+'\n';
}

struct File {
    int fd{-1};
    explicit File(int f=-1) : fd(f) {}
    File(const File&)=delete;
    File(File&& other) noexcept : fd(std::exchange(other.fd,-1)) {}
    bool close() noexcept { return fd<0 || ::close(std::exchange(fd,-1))==0; }
    ~File() { close(); }
};

File directory(const std::filesystem::path& root) {
    // Walk from stable descriptors so O_NOFOLLOW covers every component.
    if (root.empty() || root.native().find('\0')!=std::string::npos) return File{};
    constexpr int flags=O_DIRECTORY|O_RDONLY|O_CLOEXEC|O_NOFOLLOW;
    File dir(::open(root.is_absolute() ? "/" : ".",flags));
    for (const auto& part : root.relative_path()) {
        if (part.empty() || part==".") continue;
        if (part==".." || dir.fd<0) return File{};
        File next(openat(dir.fd,part.c_str(),flags));
        std::swap(dir.fd,next.fd);
    }
    struct stat st{};
    if (dir.fd<0 || fstat(dir.fd,&st) || st.st_uid!=geteuid() || (st.st_mode&07777)!=0700)
        return File{};
    return dir;
}

bool trusted(const struct stat& st) {
    return S_ISREG(st.st_mode) && st.st_uid==geteuid() && st.st_nlink==1 && !(st.st_mode&0077);
}
} // namespace

std::string workload_key(const Binding& b) {
    if (!valid_hash(b.graph) || !b.shape.rows || !b.shape.cols || !b.calls ||
        b.shape.rows>INT64_MAX || b.shape.cols>INT64_MAX || b.calls>INT64_MAX)
        throw std::invalid_argument("invalid session workload identity");
    // Field order is part of python/axon_adaptive.py workload_key().
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << R"(["axon.adaptive.1",1,")" << b.graph << R"(","f32",[)"
        << b.shape.rows << ',' << b.shape.cols << "]," << b.calls << R"(,"inference.session")";
    for (auto field : {&b.workload,&b.device,&b.driver,&b.abi,&b.topology})
        out << ',' << label(*field);
    out << ']';
    return digest(out.view());
}

namespace {
bool lock_cache(int fd,int mode,clock::time_point limit) {
    if (limit==clock::time_point::max()) return flock(fd,mode)==0;
    for (;;) {
        check_budget(limit);
        if (!flock(fd,mode|LOCK_NB)) return true;
        if (errno!=EWOULDBLOCK && errno!=EINTR) return false;
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}
std::string read_bytes(const std::filesystem::path& root,const std::string& target,std::string& reason,
                       clock::time_point limit) {
    File dir=directory(root);
    reason="untrusted";
    // Pair with the publisher's directory lock. An atomic replacement
    // otherwise drops the old file's link count between openat and fstat.
    if (dir.fd<0 || !lock_cache(dir.fd,LOCK_SH,limit)) return {};
    File in(openat(dir.fd,target.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK));
    if (in.fd<0) {
        if (errno==ENOENT) reason="miss";
        return {};
    }
    struct stat st{};
    if (fstat(in.fd,&st) || !trusted(st)) return {};
    reason="invalid";
    if (st.st_size<=0 || std::uint64_t(st.st_size)>max_bytes) return {};
    std::array<char,max_bytes+1> text;
    if (::read(in.fd,text.data(),text.size())!=st.st_size) return {};
    return {text.data(),static_cast<std::size_t>(st.st_size)};
}

void write_bytes(const std::filesystem::path& root,const std::string& target,std::string_view bytes,
                 clock::time_point limit=clock::time_point::max()) {
    File dir=directory(root);
    if (dir.fd<0 || !lock_cache(dir.fd,LOCK_EX,limit))
        throw std::runtime_error("private inference profile directory required");
    struct stat st{};
    const bool exists=fstatat(dir.fd,target.c_str(),&st,AT_SYMLINK_NOFOLLOW)==0;
    if (exists ? !trusted(st) : errno!=ENOENT)
        throw std::runtime_error("unsafe inference profile target");
    std::array<unsigned char,16> nonce;
    if (RAND_bytes(nonce.data(),nonce.size())!=1)
        throw std::runtime_error("cannot name temporary inference profile");
    auto tmp=".inference-"+encode_hex(nonce);
    File out(openat(dir.fd,tmp.c_str(),O_CREAT|O_EXCL|O_WRONLY|O_NOFOLLOW|O_CLOEXEC,0600));
    if (out.fd<0) throw std::runtime_error("cannot create temporary inference profile");
    if (fchmod(out.fd,0600) || ::write(out.fd,bytes.data(),bytes.size())!=ssize_t(bytes.size()) ||
        fsync(out.fd) || !out.close() || renameat(dir.fd,tmp.c_str(),dir.fd,target.c_str())) {
        unlinkat(dir.fd,tmp.c_str(),0);
        throw std::runtime_error("cannot commit inference profile");
    }
    if (fsync(dir.fd)) throw std::runtime_error("cannot sync inference profile directory");
}
constexpr std::string_view admission_schema="AXON-inference-qualified/1";
std::string certificate(const std::string& key,std::int64_t created,unsigned ttl,const Qualification& q) {
    const auto& r=q.route;
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << admission_schema << ' ' << key << '\n' << created << ' ' << ttl << '\n'
        << r.name << ' ' << r.p50_ns << ' ' << r.p99_ns << ' ' << r.max_ns << ' ' << r.admission_ns
        << ' ' << q.arrivals << ' ' << q.windows << ' ' << q.horizon_ns << ' ' << q.background_min << '\n';
    auto body=out.str();
    return body+digest(body)+'\n';
}

bool passes(const Goal& g,const Qualification& q) {
    const auto& r=q.route;
    if (!g.fixed_arrivals() || !g.burst || !g.samples || !valid(r) || r.misses ||
        r.max_ns>=g.deadline_ns || (g.latency_ns && r.p99_ns>g.latency_ns) ||
        (g.mode==Mode::strict ? !r.admission_ns || r.admission_ns>=g.deadline_ns : r.admission_ns!=0) ||
        q.windows!=g.repeats+1 || q.arrivals!=g.samples*q.windows ||
        q.horizon_ns!=((g.samples-1)/g.burst+1)*g.period_ns || !q.horizon_ns) return false;
    if (!g.background) return q.background_min==0;
    if (!g.background_period_ns) return false;
    const auto offered=1+(q.horizon_ns-1)/g.background_period_ns;
    return q.background_min<=offered && offered<=65536 &&
        (g.min_background_per_second ?
            q.background_min*1'000'000'000ULL/q.horizon_ns>=g.min_background_per_second :
            q.background_min==offered);
}
} // namespace

std::optional<Qualification> read_qualification(const Goal& g,const std::string& key,std::string& reason,
                                                 clock::time_point limit) {
    reason="invalid";
    if (!valid_hash(key)) return {};
    const auto raw=read_bytes(g.profiles,key+".qualified",reason,limit);
    if (raw.empty()) return {};
    std::istringstream in(raw);
    in.imbue(std::locale::classic());
    std::string tag,id;
    std::int64_t created{};
    unsigned ttl{};
    Qualification q;
    auto& r=q.route;
    if (!(in >> tag >> id >> created >> ttl >> r.name >> r.p50_ns >> r.p99_ns >> r.max_ns >>
          r.admission_ns >> q.arrivals >> q.windows >> q.horizon_ns >> q.background_min) ||
        tag!=admission_schema || id!=key || created<=0 || !ttl || ttl>max_ttl || !passes(g,q) ||
        raw!=certificate(key,created,ttl,q)) return {};
    const auto current=now();
    if (created>current || current-created>=std::min(ttl,g.ttl_seconds)) {
        reason="expired";
        return {};
    }
    q.expires=created+std::min(ttl,g.ttl_seconds);
    reason="hit";
    return q;
}

std::int64_t publish_qualification(const Goal& g,const std::string& key,const Qualification& q) {
    if (!valid_hash(key) || !passes(g,q)) throw std::runtime_error("incomplete qualification");
    const auto created=now();
    write_bytes(g.profiles,key+".qualified",certificate(key,created,g.ttl_seconds,q));
    return created+g.ttl_seconds;
}

QualificationWriter::QualificationWriter(const Goal& g,const std::string& key) {
    File dir=directory(g.profiles);
    if (!valid_hash(key) || dir.fd<0) throw std::runtime_error("invalid qualification directory");
    // Keep the lock inode for future writers. Removing it while locked would
    // allow a second process to create a new independent lock of the same name.
    File writer(openat(dir.fd,(key+".qualifying").c_str(),
                       O_CREAT|O_RDWR|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK,0600));
    struct stat lock{};
    if (writer.fd<0 || fstat(writer.fd,&lock) || !trusted(lock) || flock(writer.fd,LOCK_EX|LOCK_NB))
        throw std::runtime_error("qualification writer busy or unsafe");
    if (flock(dir.fd,LOCK_EX)) throw std::runtime_error("cannot lock qualification directory");
    const auto target=key+".qualified";
    struct stat st{};
    if (fstatat(dir.fd,target.c_str(),&st,AT_SYMLINK_NOFOLLOW)==0) {
        if (!trusted(st) || unlinkat(dir.fd,target.c_str(),0) || fsync(dir.fd))
            throw std::runtime_error("cannot retire previous qualification");
    } else if (errno!=ENOENT) throw std::runtime_error("cannot inspect previous qualification");
    fd_=std::exchange(writer.fd,-1);
}

QualificationWriter::~QualificationWriter() { ::close(fd_); }

std::optional<Saved> read_profile(const std::filesystem::path& root, const std::string& key,
                                  unsigned ttl_seconds, std::string& reason, clock::time_point limit) {
    reason="invalid";
    if (!valid_hash(key) || !ttl_seconds || ttl_seconds>max_ttl) return {};
    const auto raw=read_bytes(root,key+".inference",reason,limit);
    if (raw.empty()) return {};
    std::istringstream data(raw);
    data.imbue(std::locale::classic());
    std::string tag,id;
    std::int64_t created{};
    unsigned ttl{};
    Saved row;
    if (!(data >> tag >> id >> created >> ttl >> row.name >> row.p50_ns >> row.p99_ns >>
          row.max_ns >> row.misses >> row.admission_ns) ||
        tag!=schema || id!=key || created<=0 || !ttl || ttl>max_ttl || !valid(row) ||
        raw!=encode(key,created,ttl,row)) return {};
    const auto current=now();
    if (created>current || current-created>=std::min(ttl,ttl_seconds)) {
        reason="expired";
        return {};
    }
    reason="hit";
    return row;
}

void save_profile(const std::filesystem::path& root, const std::string& key, unsigned ttl_seconds,
                  const Saved& row, clock::time_point limit) {
    const auto created=now();
    if (!valid_hash(key) || !ttl_seconds || ttl_seconds>max_ttl || !valid(row) || created<=0)
        throw std::invalid_argument("invalid inference profile");
    auto bytes=encode(key,created,ttl_seconds,row);
    write_bytes(root,key+".inference",bytes,limit);
}
} // namespace axon::inference::detail
