#include <math.h>
#include <stddef.h>
#include <stdint.h>

static inline float unpack_byte(uint8_t byte) {
    return ((float)byte - 128.0f) / 127.0f;
}

static inline float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline uint8_t update(float x, float keep, float candidate) {
    float next = candidate + keep * (x - candidate);
    float bound = next < -1.f ? -1.f : (next > 1.f ? 1.f : next);
    return (uint8_t)(nearbyintf(bound * 127.0f) + 128.0f);
}

/* Token embeddings and the input affine transform are constant for a frozen net. */
void gru_compact(const uint8_t *data, size_t count, const float *packed,
                 const uint8_t *head, uint8_t *action, uint8_t *state) {
    const float *weight = packed + 256 * 6;
    const float *bias = weight + 12;
    for (size_t i = 0; i < count; ++i) {
        uint8_t a = 128, b = 128;
        for (int t = 0; t < 16; ++t) {
            const float *in = packed + 6 * data[16*i+t];
            float x = unpack_byte(a), y = unpack_byte(b), h[6];
            for (int k = 0; k < 6; ++k) {
                h[k] = (weight[2*k] * x + weight[2*k+1] * y) + bias[k];
            }
            float reset0 = sigmoid(in[0] + h[0]), reset1 = sigmoid(in[1] + h[1]);
            float keep0 = sigmoid(in[2] + h[2]), keep1 = sigmoid(in[3] + h[3]);
            float cand0 = tanhf(in[4] + reset0 * h[4]), cand1 = tanhf(in[5] + reset1 * h[5]);
            a = update(x, keep0, cand0);
            b = update(y, keep1, cand1);
        }
        state[2*i] = a;
        state[2*i+1] = b;
        action[i] = head[(a << 8) | b];
    }
}

/* Full frozen transition map for every ordered state and incoming byte. */
void gru_lookup(const uint8_t *data, size_t count, const uint16_t *table,
                const uint8_t *head, uint8_t *action, uint8_t *state) {
    for (size_t i = 0; i < count; ++i) {
        uint16_t s = 0x8080;
        for (int t = 0; t < 16; ++t) {
            s = table[((size_t)data[16*i+t] << 16) | s];
        }
        state[2*i] = (uint8_t)(s >> 8);
        state[2*i+1] = (uint8_t)s;
        action[i] = head[s];
    }
}

/* Compile the final command of the pair controller too, under the same 64 KiB allowance. */
void dp_lookup(const uint8_t *data, size_t count, const uint16_t *ranks,
               const uint8_t *head, uint8_t *action, uint8_t *state) {
    for (size_t i = 0; i < count; ++i) {
        const uint8_t *x = data + 16 * i;
        uint8_t a = x[0], b = x[1];
        for (int j = 2; j < 16; ++j) {
            uint8_t c = x[j];
            const uint16_t *v = ranks + (j - 2) * 1024;
            int l = (a & 15) + (a >> 7)*16;
            int r = (b & 15) + (b >> 7)*16;
            int s = (c & 15) + (c >> 7)*16;
            uint16_t bc = v[32*r+s], ac = v[32*l+s], ab = v[32*l+r];
            if (bc >= ac && bc >= ab) {
                a = b;
                b = c;
            } else if (ac >= ab) {
                b = c;
            }
        }
        state[i*2] = a;
        state[i*2+1] = b;
        action[i] = head[(a << 8) | b];
    }
}
