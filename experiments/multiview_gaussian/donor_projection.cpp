#include <algorithm>
#include <cmath>
#include <cstddef>
extern "C" void projected(int sets, int n, int h, int w, const float *a,
                          const float *x, const float *scale,
                          const float *weights, float *output) {
  const float f2 = std::max(0.0f, a[12]);
  for (int s = 0; s < sets; ++s) {
    auto out = output + std::size_t(s) * h * w;
    std::fill(out, out + std::size_t(h) * w, 1.0f);
    auto p = x + std::size_t(s) * n * 3;
    auto opacity = weights + std::size_t(s) * n;
    for (int i = 0; i < n; ++i, p += 3) {
      if (opacity[i] < 0.01f)
        continue;
      const float z = p[0] * a[8] + p[1] * a[9] + p[2] * a[10] + a[11];
      if (!(z > 0.1f))
        continue;
      const float u = (p[0] * a[0] + p[1] * a[1] + p[2] * a[2] + a[3]) / z;
      const float v = (p[0] * a[4] + p[1] * a[5] + p[2] * a[6] + a[7]) / z;
      const float s2 = std::min(9.f, 0.28f + f2 * scale[i] / (z * z));
      const float radius = 2.5f * std::sqrt(s2);
      if (!(u >= -radius && u < w + radius && v >= -radius && v < h + radius))
        continue;
      const int l = std::max(0, int(std::ceil(u - radius))),
                r = std::min(w - 1, int(u + radius));
      const int t = std::max(0, int(std::ceil(v - radius))),
                b = std::min(h - 1, int(v + radius));
      const float inv = -.5f / s2;
      const float mass = opacity[i] * (1.f - 0.28f / s2);
      float xd[17];
      for (int j = l; j <= r; j++)
        xd[j - l] = std::exp((j - u) * (j - u) * inv);
      for (int k = t; k <= b; k++) {
        float y = mass * std::exp((k - v) * (k - v) * inv);
        float *dest = out + k * w;
        for (int j = l; j <= r; j++)
          dest[j] *= 1.f - xd[j - l] * y;
      }
    }
    for (int i = 0; i < h * w; i++)
      out[i] = 1.0f - out[i];
  }
}
