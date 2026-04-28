#include "DSP_Modules.h"

DCRemove::DCRemove(float R_coeff) : R(R_coeff) {}

// Direct Form I DC blocker: y[n] = x[n] - x[n-1] + R * y[n-1]
float DCRemove::process(float x) {
    float y = x - prevX + (R * prevY);
    prevX = x;
    prevY = y;
    return y;
}

void DCRemove::reset() {
    prevX = 0.0f;
    prevY = 0.0f;
}
