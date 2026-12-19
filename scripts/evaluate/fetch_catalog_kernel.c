#include <stddef.h>
#include <stdint.h>

static int type_id(uint8_t token) {
    return (token & 15) + (token >> 7) * 16;
}

/* The only per-episode persistent state is the pair of bytes a and b.
   Each row of the value table preserves the exact ordering, including ties. */
void catalog(const uint8_t *data, size_t count, const uint16_t *ranks,
             const double *prediction, uint8_t *action, uint8_t *retained) {
    for (size_t i = 0; i < count; ++i) {
        const uint8_t *x = data + 16 * i;
        uint8_t a = x[0], b = x[1];
        for (int j = 2; j < 16; ++j) {
            uint8_t c = x[j];
            const uint16_t *v = ranks + (j - 2) * 1024;
            int l = type_id(a), r = type_id(b), s = type_id(c);
            uint16_t bc = v[32 * r + s], ac = v[32 * l + s], ab = v[32 * l + r];
            if (bc >= ac && bc >= ab) {
                a = b;
                b = c;
            } else if (ac >= ab) {
                b = c;
            }
        }
        retained[i * 2] = a;
        retained[i * 2 + 1] = b;
        double best = -1.;
        int choice = 0;
        for (int n = 0; n < 8; ++n) {
            int u = (a >> 4) == n ? a & 15 : ((b >> 4) == n ? b & 15 : 16);
            for (int f = 8; f < 16; ++f) {
                int w = (a >> 4) == f ? a & 15 : ((b >> 4) == f ? b & 15 : 16);
                double p = prediction[u * 17 + w];
                if (p > best) {
                    best = p;
                    choice = 8 * n + (f - 8);
                }
            }
        }
        action[i] = (uint8_t) choice;
    }
}
