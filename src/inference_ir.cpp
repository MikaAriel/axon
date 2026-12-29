#include "inference_detail.hpp"
#include "packed_shape.hpp"
#include <openssl/sha.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

namespace axon::inference::detail {
namespace {
static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559 &&
              sizeof(double)==8 && std::numeric_limits<double>::is_iec559);
constexpr std::size_t max_weights = 1u << 30, max_entries = 4096;
constexpr std::size_t header = 64, shape_bytes = 12, node_bytes = 48;
constexpr std::size_t max_file = header + (2*max_entries+1)*shape_bytes + max_entries*node_bytes + max_weights;

void check(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

// Decode scalars individually. Neither host struct padding nor alignment
// of the caller's byte span is part of the wire format.
struct Reader {
    std::span<const std::byte> bytes;
    auto take(std::size_t n) {
        check(n<=bytes.size(), "truncated AXIR");
        auto result = bytes.first(n);
        bytes = bytes.subspan(n);
        return result;
    }
    template<class T> T get() {
        T x;
        std::memcpy(&x, take(sizeof x).data(), sizeof x);
        return x;
    }
};

void validate(Model& m) {
    const auto first = m.weights.size()+1;
    m.last_use.resize(m.shapes.size());
    for (std::size_t i=0; i<m.nodes.size(); ++i) {
        const auto& n = m.nodes[i];
        const auto index = first+i;
        auto operand = [&](std::uint64_t id) {
            check(id<index, "invalid or forward AXIR reference");
            m.last_use[id]=index;
            return m.shapes[id];
        };
        const auto a = operand(n.a);
        const bool has_b = n.b!=UINT64_MAX, has_c = n.c!=UINT64_MAX;
        const auto b = has_b ? operand(n.b) : Shape{};
        const auto c = has_c ? operand(n.c) : Shape{};
        if (axon::detail::packed_op(n.op)) {
            const auto out=axon::detail::packed_shape(n,{a.rows,a.cols},{b.rows,b.cols},{c.rows,c.cols});
            check(out.rows && out.cols, "invalid packed AXIR operands or parameters");
            check(out.rows==m.shapes[index].rows && out.cols==m.shapes[index].cols,
                  "declared AXIR result shape mismatch");
            continue;
        }
        const bool product=n.op==AXON_OP_BATCH_MATMUL || n.op==AXON_OP_BATCH_MATMUL_T;
        check((product ? n.batches && a.rows%n.batches==0 : n.batches==1) &&
              n.scale==1 && (n.op==AXON_OP_LAYER_NORM || n.epsilon==1e-5) &&
              n.epsilon<=std::numeric_limits<float>::max() && n.epsilon>0 && float(n.epsilon)>0,
              "unsupported AXIR batch, scale or epsilon");
        const Shape bias{1,a.cols};
        auto out = a;
        switch (n.op) {
        case AXON_OP_SUM: case AXON_OP_MEAN: case AXON_OP_MAX: case AXON_OP_MIN:
            out.cols=1;
            [[fallthrough]];
        case AXON_OP_SOFTMAX: case AXON_OP_RELU: case AXON_OP_GELU: case AXON_OP_SILU:
        case AXON_OP_TANH: case AXON_OP_SIGMOID: case AXON_OP_SOFTPLUS:
            check(!has_b && !has_c, "invalid unary operands");
            break;
        case AXON_OP_LAYER_NORM:
            check((!has_b || b==bias) && (!has_c || c==bias), "invalid normalization parameters");
            break;
        case AXON_OP_ADD: case AXON_OP_MUL:
            check(!has_c && b==a, "pointwise shape mismatch");
            break;
        case AXON_OP_ADD_BIAS:
            check(!has_c && b==bias, "invalid row bias");
            break;
        case AXON_OP_TRANSPOSE:
            check(!has_b && !has_c, "invalid transpose operands");
            std::swap(out.rows,out.cols);
            break;
        case AXON_OP_BATCH_MATMUL: case AXON_OP_BATCH_MATMUL_T: {
            const bool transpose = n.op==AXON_OP_BATCH_MATMUL_T;
            check(has_b && !has_c && b.rows%n.batches==0 &&
                  a.cols==(transpose ? b.cols : b.rows/n.batches), "invalid matrix product");
            out.cols=transpose ? b.rows/n.batches : b.cols;
            break;
        }
        case attention:
            check(m.nodes.size()==1 && n.a==0 && n.b>0 && n.c>0 &&
                  b==c && b.cols==a.cols, "expected standalone attention with fixed K,V");
            break;
        default: throw std::invalid_argument("unsupported AXIR operator " + std::to_string(n.op));
        }
        check(out==m.shapes[index], "declared AXIR result shape mismatch");
    }
    check(std::find(m.last_use.begin(),m.last_use.end()-1,0)==m.last_use.end()-1,
          "unused AXIR input, weight or node");
}
} // namespace

Model parse(std::span<const std::byte> data) {
    check(std::endian::native==std::endian::little, "AXIR requires a little-endian host");
    Reader r{data};
    check(!std::memcmp(r.take(8).data(),"AXONIR1\0",8) && r.get<uint32_t>()==1, "unsupported AXIR version");
    check(r.get<uint32_t>()==32, "AXIR requires FP32");
    const auto w=r.get<uint32_t>(), n=r.get<uint32_t>();
    const auto bytes=r.get<uint64_t>();
    check(w<=max_entries && n && n<=max_entries && bytes<=max_weights, "AXIR count or size limit");
    const auto count=1+w+n;
    check(data.size()==header+shape_bytes*count+node_bytes*n+bytes, "AXIR length mismatch");
    const auto expected=r.take(SHA256_DIGEST_LENGTH);
    std::array<unsigned char,SHA256_DIGEST_LENGTH> digest;
    if (!SHA256(reinterpret_cast<const unsigned char*>(r.bytes.data()), r.bytes.size(), digest.data()))
        throw std::runtime_error("SHA256 unavailable");
    check(!std::memcmp(digest.data(),expected.data(),digest.size()), "AXIR SHA256 mismatch");
    Model m;
    for (auto x : digest) {
        constexpr char hex[]="0123456789abcdef";
        m.digest+=hex[x>>4];
        m.digest+=hex[x&15];
    }
    m.shapes.reserve(count);
    std::uint64_t total=0;
    for (unsigned i=0; i<count; ++i) {
        Shape s{r.get<uint32_t>(),r.get<uint32_t>()};
        check(s.rows && s.cols && s.rows<=(1u<<28)/s.cols, "AXIR shape limit");
        check(r.get<uint32_t>()==s.cols, "AXIR requires packed row strides");
        if (i && i<=w) total+=s.size()*sizeof(float);
        m.shapes.push_back(s);
    }
    check(total==bytes, "AXIR weight extent mismatch");
    m.nodes.reserve(n);
    for (unsigned i=0; i<n; ++i)
        m.nodes.push_back({r.get<uint32_t>(),r.get<uint32_t>(),r.get<uint64_t>(),
                           r.get<uint64_t>(),r.get<uint64_t>(),r.get<double>(),r.get<double>()});
    m.weights.resize(w);
    validate(m);
    for (unsigned i=0; i<w; ++i) {
        auto& weight=m.weights[i];
        weight.resize(m.shapes[i+1].size());
        const auto source=r.take(weight.size()*sizeof(float));
        std::memcpy(weight.data(),source.data(),source.size());
        check(std::ranges::all_of(weight, [](float x){ return std::isfinite(x); }), "non-finite AXIR weight");
    }
    return m;
}

std::vector<std::byte> read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto size=file.tellg();
    if (size<0 || std::uint64_t(size)>max_file) throw std::runtime_error("cannot open AXIR or file too large");
    std::vector<std::byte> data(static_cast<std::size_t>(size));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(data.data()),size) || file.peek()!=EOF)
        throw std::runtime_error("cannot read AXIR file");
    return data;
}
} // namespace axon::inference::detail
