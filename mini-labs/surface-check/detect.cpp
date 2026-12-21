#include <cstdint>
#include <vector>
#include <algorithm>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

// Return the largest dark component and its half-open box [x0,y0,x1,y1).
// A positive radius selects a local mean. Radius zero uses a fixed grey level.
extern "C" API int detect(const uint8_t* gray, int w, int h, int radius,
                           int threshold, int* box) noexcept {
    if (!gray || !box || w <= 0 || h <= 0 || w > 4096 || h > 4096 ||
        radius < 0 || radius > 4096 || threshold < 0 || threshold > 255) return -1;
    try {
        const int stride = w + 1;
        std::vector<int64_t> sums(stride * (h+1), 0);
        std::vector<uint8_t> dark(w*h);
        std::fill(box, box+4, 0);
        if (radius) {
            for (int y=0; y<h; ++y) {
                int64_t row=0;
                for (int x=0; x<w; ++x) {
                    row += gray[y*w+x];
                    sums[(y+1)*stride+x+1] = sums[y*stride+x+1] + row;
                }
            }
        }
        for (int i=0; i<w*h; ++i) {
            if (!radius) { dark[i] = gray[i] < threshold; continue; }
            const int x=i%w, y=i/w;
            const int l=std::max(0,x-radius), r=std::min(w,x+radius+1);
            const int t=std::max(0,y-radius), b=std::min(h,y+radius+1);
            auto total=sums[b*stride+r]-sums[t*stride+r]-sums[b*stride+l]+sums[t*stride+l];
            dark[i] = total > int64_t(gray[i]+threshold)*(r-l)*(b-t);
        }
        int best=0;
        std::vector<int> todo;
        auto visit = [&](int j) {
            if (dark[j]) { dark[j]=0; todo.push_back(j); }
        };
        for (int i=0; i<w*h; ++i) {
            if (!dark[i]) continue;
            int l=w, t=h, r=0, b=0, area=0;
            visit(i);
            while (!todo.empty()) {
                const int j=todo.back(); todo.pop_back(); ++area;
                const int x=j%w, y=j/w;
                l=std::min(l,x); t=std::min(t,y);
                r=std::max(r,x+1); b=std::max(b,y+1);
                if (x) visit(j-1);
                if (x+1<w) visit(j+1);
                if (y) visit(j-w);
                if (y+1<h) visit(j+w);
            }
            if (area>best) {
                best=area; box[0]=l; box[1]=t; box[2]=r; box[3]=b;
            }
        }
        return best;
    } catch (...) { return -2; }
}
