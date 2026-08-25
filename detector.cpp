#include "detector.h"
#include "gpukernels.cu"
#include "stb_image.h"
#include <cstdio>
#include <cmath>
#include <algorithm>

Detector::Detector() : gpu(nullptr) {
    gpu = new GpuAccel();
}

Detector::~Detector() {
    delete gpu;
}

std::vector<DetectedBlock> Detector::detect(const char* image_path, int block_size) {
    int w, h, ch;
    unsigned char* data = stbi_load(image_path, &w, &h, &ch, 3);
    if (!data) {
        printf("[err] cannot load %s\n", image_path);
        return {};
    }
    printf("[info] loaded %s (%dx%d)\n", image_path, w, h);
    auto result = detect_from_rgb(data, w, h, block_size);
    stbi_image_free(data);
    return result;
}

std::vector<DetectedBlock> Detector::detect_from_rgb(const unsigned char* rgb, int w, int h, int block_size) {
    candidates.clear();
    printf("[detect] gpu=%s, block_size=%d\n", gpu->has_gpu ? "yes" : "no", block_size);

    if (!gpu->load(rgb, w, h)) {
        printf("[err] gpu load failed\n");
        return {};
    }

    int gw = (w - block_size) / block_size + 1;
    int gh = (h - block_size) / block_size + 1;
    int grid_step = block_size;

    printf("[detect] scanning %dx%d grid\n", gw, gh);

    std::vector<float> var_grid(gw * gh);
    gpu->variance_grid(block_size, block_size, grid_step, var_grid.data(), gw, gh);

    float mean_var = 0;
    for (int i = 0; i < gw * gh; i++) mean_var += var_grid[i];
    mean_var /= (gw * gh);

    float thresh = mean_var + 0.3f * mean_var;
    std::vector<std::pair<int,int>> high_var;
    for (int gy = 0; gy < gh; gy++) {
        for (int gx = 0; gx < gw; gx++) {
            if (var_grid[gy * gw + gx] > thresh) {
                high_var.push_back({gx, gy});
            }
        }
    }
    printf("[detect] high-variance candidates: %d\n", (int)high_var.size());

    for (auto& [gx, gy] : high_var) {
        int bx = gx * grid_step;
        int by = gy * grid_step;
        if (bx + block_size > w || by + block_size > h) continue;
        process_region(bx, by, block_size, block_size, w, h);
    }

    for (int gy = 0; gy < gh; gy++) {
        for (int gx = 0; gx < gw; gx++) {
            bool already = false;
            for (auto& [hx, hy] : high_var) {
                if (hx == gx && hy == gy) { already = true; break; }
            }
            if (!already) {
                int bx = gx * grid_step;
                int by = gy * grid_step;
                if (bx + block_size > w || by + block_size > h) continue;
                process_region(bx, by, block_size, block_size, w, h);
            }
        }
    }

    printf("[detect] found %d directional blocks\n", (int)candidates.size());
    gpu->cleanup();
    return candidates;
}

void Detector::process_region(int bx, int by, int bw, int bh, int img_w, int img_h) {
    float ar, ag, ab;
    gpu->block_avg_color(bx, by, bw, bh, ar, ag, ab);

    if (ar > 0.92f && ag > 0.92f && ab > 0.92f) return;

    for (auto& def : BLOCK_DEFS) {
        float tr = def.avg_color.r / 255.0f;
        float tg = def.avg_color.g / 255.0f;
        float tb = def.avg_color.b / 255.0f;
        float dr = ar - tr, dg = ag - tg, db = ab - tb;
        float dist = sqrtf(dr*dr + dg*dg + db*db);

        if (dist < 0.35f) {
            FaceDir face = FaceDir::UNKNOWN;
            if (def.directional) {
                face = determine_face(nullptr, img_w, bx, by, bw, bh, def.type);
            }
            Vec2 fv = face_to_vec(face);
            float conf = 1.0f - dist / 0.35f;
            candidates.push_back({bx, by, bw, bh, def.type, face, conf, fv});
            break;
        }
    }
}

FaceDir Detector::determine_face(const unsigned char* rgb, int img_w, int bx, int by, int bw, int bh,
                                  BlockType type) {
    const BlockDef& def = get_def(type);
    float best_score = -1;
    FaceDir best_face = FaceDir::UNKNOWN;

    FaceDir dirs[] = {FaceDir::NORTH, FaceDir::SOUTH, FaceDir::EAST, FaceDir::WEST, FaceDir::UP, FaceDir::DOWN};

    for (int i = 0; i < 6; i++) {
        float tr = def.face_colors[i].r / 255.0f;
        float tg = def.face_colors[i].g / 255.0f;
        float tb = def.face_colors[i].b / 255.0f;
        float score = gpu->color_match_score(bx, by, bw, bh, tr, tg, tb);
        if (score > best_score) {
            best_score = score;
            best_face = dirs[i];
        }
    }

    return best_score > 0.3f ? best_face : FaceDir::UNKNOWN;
}
