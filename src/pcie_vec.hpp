#pragma once
namespace axon::detail::pcie {
// Both addresses are slot bases aligned to 16 bytes. Only the last active
// thread handles a remainder, so no access crosses the logical message.
constexpr char vector_ptx[] = R"ptx(
.version 6.4
.target sm_70
.address_size 64
.visible .entry consume(.param .u64 dst, .param .u64 src, .param .u32 len) {
    .reg .b32 r<10>;
    .reg .b64 d<5>;
    .reg .pred p;
    mov.u32 r0, %ctaid.x;
    mov.u32 r1, %ntid.x;
    mov.u32 r2, %tid.x;
    mad.lo.u32 r0, r0, r1, r2;
    shl.b32 r0, r0, 4;
    ld.param.u32 r1, [len];
    setp.ge.u32 p, r0, r1;
    @p bra done;
    ld.param.u64 d0, [src];
    ld.param.u64 d1, [dst];
    cvt.u64.u32 d2, r0;
    add.u64 d0, d0, d2;
    add.u64 d1, d1, d2;
    sub.u32 r1, r1, r0;
    setp.lt.u32 p, r1, 16;
    @p bra tail;
    ld.global.v4.u32 {r3,r4,r5,r6}, [d0];
    st.global.v4.u32 [d1], {r3,r4,r5,r6};
    bra done;
tail:
    ld.global.u8 r3, [d0];
    st.global.u8 [d1], r3;
    add.u64 d0, d0, 1;
    add.u64 d1, d1, 1;
    sub.u32 r1, r1, 1;
    setp.ne.u32 p, r1, 0;
    @p bra tail;
done:
    ret;
}
)ptx";
} // namespace axon::detail::pcie
