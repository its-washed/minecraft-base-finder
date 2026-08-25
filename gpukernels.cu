#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

struct GpuImage {
    unsigned char* d_rgb;
    float* d_float;
    int w, h, channels;
    bool valid;
};

__global__ void kernel_rgb_to_float(const unsigned char* rgb, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = rgb[i] / 255.0f;
    }
}

__global__ void kernel_color_distance(const float* img, float cr, float cg, float cb, float* out, int w, int h) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < w * h) {
        float r = img[idx * 3 + 0] - cr;
        float g = img[idx * 3 + 1] - cg;
        float b = img[idx * 3 + 2] - cb;
        out[idx] = sqrtf(r * r + g * g + b * b);
    }
}

__global__ void kernel_block_avg_color(const float* img, int bx, int by, int bw, int bh, int img_w,
                                       float* avg_r, float* avg_g, float* avg_b) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = bw * bh;
    if (idx < total) {
        int lx = idx % bw;
        int ly = idx / bw;
        int px = bx + lx;
        int py = by + ly;
        if (px < img_w) {
            int pidx = (py * img_w + px) * 3;
            atomicAdd(avg_r, img[pidx + 0]);
            atomicAdd(avg_g, img[pidx + 1]);
            atomicAdd(avg_b, img[pidx + 2]);
        }
    }
}

__global__ void kernel_variance_grid(const float* gray, int img_w, int img_h,
                                     int bw, int bh, int step, float* var_out, int grid_w, int grid_h) {
    int gx = blockIdx.x * blockDim.x + threadIdx.x;
    int gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (gx >= grid_w || gy >= grid_h) return;

    int sx = gx * step;
    int sy = gy * step;
    if (sx + bw > img_w || sy + bh > img_h) {
        var_out[gy * grid_w + gx] = 0;
        return;
    }

    float sum = 0, sum2 = 0;
    int n = bw * bh;
    for (int ly = 0; ly < bh; ly++) {
        for (int lx = 0; lx < bw; lx++) {
            float v = gray[(sy + ly) * img_w + (sx + lx)];
            sum += v;
            sum2 += v * v;
        }
    }
    float mean = sum / n;
    var_out[gy * grid_w + gx] = (sum2 / n) - (mean * mean);
}

__global__ void kernel_sobel_edges(const float* gray, int w, int h, float* edges) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < 1 || x >= w - 1 || y < 1 || y >= h - 1) return;

    float gx = -gray[(y-1)*w + (x-1)] + gray[(y-1)*w + (x+1)]
               -2*gray[y*w + (x-1)]     + 2*gray[y*w + (x+1)]
               -gray[(y+1)*w + (x-1)]   + gray[(y+1)*w + (x+1)];
    float gy = -gray[(y-1)*w + (x-1)] - 2*gray[(y-1)*w + x] - gray[(y-1)*w + (x+1)]
               +gray[(y+1)*w + (x-1)] + 2*gray[(y+1)*w + x] + gray[(y+1)*w + (x+1)];
    edges[y * w + x] = sqrtf(gx * gx + gy * gy);
}

__global__ void kernel_gaussian_blur(const float* in, float* out, int w, int h, const float* kernel, int ks) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    int half = ks / 2;
    float sum = 0;
    for (int ky = -half; ky <= half; ky++) {
        for (int kx = -half; kx <= half; kx++) {
            int sx = x + kx, sy = y + ky;
            if (sx < 0) sx = 0;
            if (sx >= w) sx = w - 1;
            if (sy < 0) sy = 0;
            if (sy >= h) sy = h - 1;
            sum += in[sy * w + sx] * kernel[(ky + half) * ks + (kx + half)];
        }
    }
    out[y * w + x] = sum;
}

class GpuAccel {
public:
    GpuImage img;
    bool has_gpu;

    GpuAccel() : has_gpu(false) {
        int dev = -1;
        cudaError_t err = cudaGetDevice(&dev);
        has_gpu = (err == cudaSuccess);
        if (has_gpu) {
            cudaDeviceProp prop;
            cudaGetDeviceProperties(&prop, dev);
            printf("[gpu] %s (%.1f GB)\n", prop.name, prop.totalGlobalMem / 1e9);
        } else {
            printf("[gpu] no CUDA, using CPU fallback\n");
        }
    }

    bool load(const unsigned char* rgb, int w, int h) {
        img.w = w;
        img.h = h;
        img.channels = 3;
        int nbytes = w * h * 3;
        int nfloats = w * h * 3;

        if (has_gpu) {
            cudaMalloc(&img.d_rgb, nbytes);
            cudaMalloc(&img.d_float, nfloats * sizeof(float));
            cudaMemcpy(img.d_rgb, rgb, nbytes, cudaMemcpyHostToDevice);
            int blocks = (nfloats + 255) / 256;
            kernel_rgb_to_float<<<blocks, 256>>>(img.d_rgb, img.d_float, nfloats);
            img.valid = (cudaGetLastError() == cudaSuccess);
        } else {
            img.d_rgb = nullptr;
            img.d_float = new float[nfloats];
            for (int i = 0; i < nfloats; i++) img.d_float[i] = rgb[i] / 255.0f;
            img.valid = true;
        }
        return img.valid;
    }

    void block_avg_color(int bx, int by, int bw, int bh, float& ar, float& ag, float& ab) {
        ar = ag = ab = 0;
        if (has_gpu) {
            float *dr, *dg, *db;
            cudaMalloc(&dr, sizeof(float));
            cudaMalloc(&dg, sizeof(float));
            cudaMalloc(&db, sizeof(float));
            cudaMemset(dr, 0, sizeof(float));
            cudaMemset(dg, 0, sizeof(float));
            cudaMemset(db, 0, sizeof(float));
            int n = bw * bh;
            int blocks = (n + 255) / 256;
            kernel_block_avg_color<<<blocks, 256>>>(img.d_float, bx, by, bw, bh, img.w, dr, dg, db);
            cudaMemcpy(&ar, dr, sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&ag, dg, sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&ab, db, sizeof(float), cudaMemcpyDeviceToHost);
            ar /= n; ag /= n; ab /= n;
            cudaFree(dr); cudaFree(dg); cudaFree(db);
        } else {
            int n = bw * bh;
            float sr = 0, sg = 0, sb = 0;
            for (int ly = 0; ly < bh; ly++) {
                for (int lx = 0; lx < bw; lx++) {
                    int pidx = ((by + ly) * img.w + (bx + lx)) * 3;
                    sr += img.d_float[pidx + 0];
                    sg += img.d_float[pidx + 1];
                    sb += img.d_float[pidx + 2];
                }
            }
            ar = sr / n; ag = sg / n; ab = sb / n;
        }
    }

    float color_match_score(int bx, int by, int bw, int bh, float tr, float tg, float tb) {
        if (has_gpu) {
            float *d_dist;
            cudaMalloc(&d_dist, bw * bh * sizeof(float));
            dim3 bs(16, 16);
            dim3 gs((bw + 15) / 16, (bh + 15) / 16);
            kernel_color_distance<<<gs, bs>>>(img.d_float, tr, tg, tb, d_dist, img.w, img.h);
            float *h_dist = new float[bw * bh];
            cudaMemcpy(h_dist, d_dist, bw * bh * sizeof(float), cudaMemcpyDeviceToHost);
            int close = 0;
            for (int i = 0; i < bw * bh; i++) {
                if (h_dist[i] < 0.3f) close++;
            }
            delete[] h_dist;
            cudaFree(d_dist);
            return (float)close / (bw * bh);
        } else {
            int close = 0;
            for (int ly = 0; ly < bh; ly++) {
                for (int lx = 0; lx < bw; lx++) {
                    int pidx = ((by + ly) * img.w + (bx + lx)) * 3;
                    float dr = img.d_float[pidx + 0] - tr;
                    float dg = img.d_float[pidx + 1] - tg;
                    float db = img.d_float[pidx + 2] - tb;
                    if (sqrtf(dr*dr + dg*dg + db*db) < 0.3f) close++;
                }
            }
            return (float)close / (bw * bh);
        }
    }

    void variance_grid(int bw, int bh, int step, float* h_out, int gw, int gh) {
        float* h_gray = new float[img.w * img.h];
        if (has_gpu) {
            float* d_gray;
            cudaMalloc(&d_gray, img.w * img.h * sizeof(float));
            dim3 bs(16, 16);
            dim3 gs((img.w + 15) / 16, (img.h + 15) / 16);
            kernel_gaussian_blur<<<gs, bs>>>(img.d_float, d_gray, img.w, img.h, nullptr, 3);
            float* d_var;
            cudaMalloc(&d_var, gw * gh * sizeof(float));
            kernel_variance_grid<<<gs, bs>>>(d_gray, img.w, img.h, bw, bh, step, d_var, gw, gh);
            cudaMemcpy(h_out, d_var, gw * gh * sizeof(float), cudaMemcpyDeviceToHost);
            cudaFree(d_gray);
            cudaFree(d_var);
        } else {
            for (int gy = 0; gy < gh; gy++) {
                for (int gx = 0; gx < gw; gx++) {
                    int sx = gx * step, sy = gy * step;
                    if (sx + bw > img.w || sy + bh > img.h) { h_out[gy * gw + gx] = 0; continue; }
                    float sum = 0, sum2 = 0;
                    int n = bw * bh;
                    for (int ly = 0; ly < bh; ly++) {
                        for (int lx = 0; lx < bw; lx++) {
                            int pidx = ((sy + ly) * img.w + (sx + lx)) * 3;
                            float v = 0.299f * img.d_float[pidx] + 0.587f * img.d_float[pidx+1] + 0.114f * img.d_float[pidx+2];
                            sum += v; sum2 += v * v;
                        }
                    }
                    float m = sum / n;
                    h_out[gy * gw + gx] = (sum2 / n) - m * m;
                }
            }
        }
    }

    void cleanup() {
        if (has_gpu) {
            if (img.d_rgb) cudaFree(img.d_rgb);
            if (img.d_float) cudaFree(img.d_float);
        } else {
            delete[] img.d_float;
        }
        img.valid = false;
    }
};
