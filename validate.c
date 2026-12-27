#include <stdint.h>
#include <stddef.h>
#include <string.h>
#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error little-endian required
#endif
int cmfd_valid_u32le(const unsigned char *p, size_t n) {
    if (!p || n != 2097152) return 0;
    uint32_t bad=0;
    for (size_t i=0;i<n;i+=4) {
        uint32_t v;
        memcpy(&v,p+i,4);
        bad |= (v >= UINT32_C(2130706433));
    }
    return bad==0;
}
