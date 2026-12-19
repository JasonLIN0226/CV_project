#include <math.h>
#include <stddef.h>
#include <stdint.h>

/* Row-major transposed weights. The first 16 features per token are one-hot. */
typedef struct {
    float weights[61][48], bias[48];
    float hidden[48][48], hidden_bias[48];
    float output[48][3], output_bias[3];
    float features[256][4], clock[16];
} Policy;

size_t learned_bytes(void) {
    return sizeof(Policy);
}

static inline void accumulate(float *restrict y, const float *restrict w, float value) {
    for (int i = 0; i < 48; ++i) y[i] += value * w[i];
}

static inline void token(float *y, const Policy *m, int offset, uint8_t x) {
    accumulate(y, m->weights[offset + (x & 15)], 1.f);
    for (int k = 0; k < 4; ++k)
        accumulate(y, m->weights[offset + 16 + k], m->features[x][k]);
}

static inline float silu(float x) {
    return x / (1.f + expf(-x));
}

static inline int drop(const Policy *m, uint8_t a, uint8_t b, uint8_t c, int j) {
    float first[48] = {0}, second[48] = {0}, score[3] = {0};
    token(first, m, 0, a);
    token(first, m, 20, b);
    token(first, m, 40, c);
    accumulate(first, m->weights[60], m->clock[j]);
    for (int i = 0; i < 48; ++i)
        accumulate(second, m->hidden[i], silu(first[i] + m->bias[i]));
    for (int i = 0; i < 48; ++i) {
        float y = silu(second[i] + m->hidden_bias[i]);
        for (int k = 0; k < 3; ++k) score[k] += y * m->output[i][k];
    }
    for (int k = 0; k < 3; ++k) score[k] += m->output_bias[k];
    if (score[0] >= score[1] && score[0] >= score[2]) return 0;
    return score[1] >= score[2] ? 1 : 2;
}

static inline void write_stream(const uint8_t *x, const Policy *m, uint8_t *out, uint8_t *trace) {
    uint8_t a = x[0], b = x[1];
    for (int j = 2; j < 16; ++j) {
        uint8_t c = x[j];
        int d = drop(m, a, b, c, j);
        if (d == 0) a = b;
        if (d != 2) b = c;
        if (trace) {
            trace[(j - 2) * 2] = a;
            trace[(j - 2) * 2 + 1] = b;
        }
    }
    out[0] = a;
    out[1] = b;
}

void audit_slots(const uint8_t *data, size_t count, const Policy *m, uint8_t *trace) {
    uint8_t out[2];
    for (size_t i = 0; i < count; ++i)
        write_stream(data + 16 * i, m, out, trace + i * 28);
}

void learned(const uint8_t *data, size_t count, const uint16_t *params,
             const double *prediction, uint8_t *action, uint8_t *retained) {
    const Policy *m = (const Policy *)params;
    for (size_t i = 0; i < count; ++i) {
        write_stream(data + 16 * i, m, retained + 2 * i, NULL);
        uint8_t a = retained[2 * i], b = retained[2 * i + 1];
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
        action[i] = (uint8_t)choice;
    }
}

/* Amortize the Python/C transition equally, calling each native kernel directly. */
typedef void (*runner)(const uint8_t *, size_t, const uint16_t *, const double *, uint8_t *, uint8_t *);

void repeat(runner run, size_t reps, const uint8_t *x, size_t n, const uint16_t *weights,
            const double *forecast, uint8_t *action, uint8_t *retained) {
    for (size_t i = 0; i < reps; ++i)
        run(x, n, weights, forecast, action, retained);
}
