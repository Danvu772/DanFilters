#ifndef DSP_MODULES_H
#define DSP_MODULES_H

#include <Arduino.h>

/**
 * IIRFilter - Direct Form II, statically allocated circular buffer
 *
 * SIZE must be a power of two. The bitmask trick replaces modulo with
 * bitwise AND, eliminating integer division on MCUs that lack a hardware
 * divider (e.g. ATmega2560).
 *
 * Usage:
 *   const float b[] = { 0.0675f, 0.1349f, 0.0675f };
 *   const float a[] = { 1.0f, -1.1430f, 0.4128f };
 *   IIRFilter<4> lpf(b, 3, a, 3);
 *   float y = lpf.process(x);
 */
template<int SIZE>
class IIRFilter {
    static_assert((SIZE & (SIZE - 1)) == 0, "IIR SIZE must be a power of two!");

private:
    float wHist[SIZE] = {0};
    const float *b, *a;
    int nB, nA;
    int writeIndex = 0;
    const int mask = SIZE - 1;

public:
    IIRFilter(const float* b_coeffs, int nB_count, const float* a_coeffs, int nA_count)
        : b(b_coeffs), a(a_coeffs), nB(nB_count), nA(nA_count) {}

    inline float process(float x) {
        float wn = x;
        int readIdx = (writeIndex - 1) & mask;

        // Feedback: wn = x - a1*w[n-1] - a2*w[n-2] - ...
        for (int i = 1; i < nA; i++) {
            wn -= a[i] * wHist[readIdx];
            readIdx = (readIdx - 1) & mask;
        }

        float y = b[0] * wn;
        readIdx = (writeIndex - 1) & mask;

        // Feedforward: y = b0*wn + b1*w[n-1] + b2*w[n-2] + ...
        for (int i = 1; i < nB; i++) {
            y += b[i] * wHist[readIdx];
            readIdx = (readIdx - 1) & mask;
        }

        wHist[writeIndex] = wn;
        writeIndex = (writeIndex + 1) & mask;
        return y;
    }

    void reset() {
        for (int i = 0; i < SIZE; i++) wHist[i] = 0.0f;
        writeIndex = 0;
    }
};

/**
 * FIRFilter - direct convolution, statically allocated circular buffer
 *
 * TAPS must be a power of two. For an N-tap FIR design, round N up to the
 * next power of two and pass only the first N coefficients.
 *
 * Usage:
 *   const float h[] = { 0.1f, 0.15f, 0.5f, 0.15f, 0.1f, 0.0f, 0.0f, 0.0f };
 *   FIRFilter<8> fir(h);
 *   float y = fir.process(x);
 */
template<int TAPS>
class FIRFilter {
    static_assert((TAPS & (TAPS - 1)) == 0, "FIR TAPS must be a power of two!");

private:
    float xHist[TAPS] = {0};
    const float* b;
    int writeIndex = 0;
    const int mask = TAPS - 1;

public:
    FIRFilter(const float* b_coeffs) : b(b_coeffs) {}

    inline float process(float x) {
        xHist[writeIndex] = x;
        float y = 0.0f;
        int readIdx = writeIndex;

        for (int i = 0; i < TAPS; i++) {
            y += b[i] * xHist[readIdx];
            readIdx = (readIdx - 1) & mask;
        }

        writeIndex = (writeIndex + 1) & mask;
        return y;
    }

    void reset() {
        for (int i = 0; i < TAPS; i++) xHist[i] = 0.0f;
        writeIndex = 0;
    }
};

/**
 * DCRemove - first-order IIR DC blocker
 *
 * Implements: y[n] = x[n] - x[n-1] + R * y[n-1]
 * R close to 1.0 gives a very low corner frequency.
 * Typical values: R = 0.95 (aggressive) to R = 0.999 (gentle, ~16 Hz at 44.1 kHz).
 *
 * Usage:
 *   DCRemove dc(0.995f);
 *   float y = dc.process(x);
 */
class DCRemove {
private:
    float R;
    float prevX = 0, prevY = 0;
public:
    DCRemove(float R_coeff);
    float process(float x);
    void reset();
};

#endif // DSP_MODULES_H
