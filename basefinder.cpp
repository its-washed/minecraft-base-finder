#include "basefinder.h"
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <map>

static const float CARDINAL[4][3] = {
    {0, 0, -1}, {0, 0, 1}, {1, 0, 0}, {-1, 0, 0}
};

static Vec2 get_right(FaceDir f) {
    switch(f) {
        case FaceDir::NORTH: return {1, 0};
        case FaceDir::SOUTH: return {-1, 0};
        case FaceDir::EAST: return {0, -1};
        case FaceDir::WEST: return {0, 1};
        default: return {1, 0};
    }
}

const char* cardinal_name(FaceDir f) {
    switch(f) {
        case FaceDir::NORTH: return "north";
        case FaceDir::SOUTH: return "south";
        case FaceDir::EAST: return "east";
        case FaceDir::WEST: return "west";
        default: return "south";
    }
}

std::vector<BaseCandidate> BaseFinder::find(const std::vector<DetectedBlock>& blocks,
                                            int img_w, int img_h, float fov) {
    printf("\n  COORDINATE ESTIMATION\n");

    std::vector<EstResult> all;

    printf("\n  [1/3] single-block inference\n");
    auto s1 = single_block_est(blocks, img_w, img_h, fov);
    all.insert(all.end(), s1.begin(), s1.end());
    printf("    -> %d estimates\n", (int)s1.size());

    printf("\n  [2/3] multi-block triangulation\n");
    auto s2 = multi_block_est(blocks, img_w, img_h, fov);
    all.insert(all.end(), s2.begin(), s2.end());
    printf("    -> %d estimates\n", (int)s2.size());

    printf("\n  [3/3] combining estimates\n");
    auto bases = combine(all);

    print_results(bases);
    return bases;
}

std::vector<EstResult> BaseFinder::single_block_est(const std::vector<DetectedBlock>& blocks,
                                                     int img_w, int img_h, float fov) {
    std::vector<EstResult> out;
    float half_fov = fov / 2.0f;
    float cx_screen = img_w / 2.0f;
    float cy_screen = img_h / 2.0f;

    for (auto& b : blocks) {
        if (b.face == FaceDir::UNKNOWN) continue;

        FaceDir cam = infer_camera(b.face);
        int ci = static_cast<int>(cam);
        if (ci > 3) continue;

        float bx = b.x + b.w / 2.0f;
        float by = b.y + b.h / 2.0f;
        float angle_h = ((bx - cx_screen) / cx_screen) * half_fov;
        float angle_v = ((by - cy_screen) / cy_screen) * half_fov;

        float dist = block_size_to_dist(b.w);
        float lat = tanf(angle_h * 3.14159f / 180.0f) * dist;

        Vec2 right = get_right(cam);
        int ex = (int)(CARDINAL[ci][0] * dist + right.x * lat);
        int ez = (int)(CARDINAL[ci][2] * dist + right.y * lat);
        int ey = (int)(64 - angle_v * 0.5f);

        out.push_back({ex, ez, ey, b.confidence * 0.6f, cam, "single_block", 1});
    }
    return out;
}

std::vector<EstResult> BaseFinder::multi_block_est(const std::vector<DetectedBlock>& blocks,
                                                    int img_w, int img_h, float fov) {
    std::vector<EstResult> out;
    std::map<std::string, std::vector<const DetectedBlock*>> groups;

    for (auto& b : blocks) {
        if (b.face == FaceDir::UNKNOWN) continue;
        std::string key = std::string(block_name(b.type)) + "_" + face_name(b.face);
        groups[key].push_back(&b);
    }

    float half_fov = fov / 2.0f;
    float cx_screen = img_w / 2.0f;

    for (auto& [key, grp] : groups) {
        if (grp.size() < 2) continue;

        FaceDir cam = infer_camera(grp[0]->face);
        int ci = static_cast<int>(cam);
        if (ci > 3) continue;

        float avg_x = 0, avg_y = 0, avg_sz = 0;
        for (auto* b : grp) {
            avg_x += b->x + b->w / 2.0f;
            avg_y += b->y + b->h / 2.0f;
            avg_sz += b->w;
        }
        avg_x /= grp.size();
        avg_y /= grp.size();
        avg_sz /= grp.size();

        float dist = block_size_to_dist((int)avg_sz);
        float lat = tanf(((avg_x - cx_screen) / cx_screen) * half_fov * 3.14159f / 180.0f) * dist;

        Vec2 right = get_right(cam);
        int ex = (int)(CARDINAL[ci][0] * dist + right.x * lat);
        int ez = (int)(CARDINAL[ci][2] * dist + right.y * lat);
        int ey = (int)(64 - (avg_y / img_h - 0.5f) * 20);

        float conf = std::min(0.95f, 0.5f + grp.size() * 0.05f);
        out.push_back({ex, ez, ey, conf, cam, "multi_block", (int)grp.size()});
    }
    return out;
}

std::vector<BaseCandidate> BaseFinder::combine(std::vector<EstResult>& all) {
    if (all.empty()) return {};

    std::sort(all.begin(), all.end(), [](const EstResult& a, const EstResult& b) {
        return a.conf > b.conf;
    });

    std::vector<bool> used(all.size(), false);
    std::vector<BaseCandidate> bases;

    for (int i = 0; i < (int)all.size(); i++) {
        if (used[i]) continue;
        std::vector<EstResult*> cluster = {&all[i]};
        used[i] = true;

        for (int j = i + 1; j < (int)all.size(); j++) {
            if (used[j]) continue;
            float dx = all[i].x - all[j].x;
            float dz = all[i].z - all[j].z;
            if (sqrtf(dx*dx + dz*dz) < 50) {
                cluster.push_back(&all[j]);
                used[j] = true;
            }
        }

        float total_conf = 0;
        float wx = 0, wy = 0, wz = 0;
        for (auto* e : cluster) {
            wx += e->x * e->conf;
            wy += e->y * e->conf;
            wz += e->z * e->conf;
            total_conf += e->conf;
        }

        int bx = (int)(wx / total_conf);
        int by = (int)(wy / total_conf);
        int bz = (int)(wz / total_conf);
        float avg_conf = total_conf / cluster.size();

        std::map<FaceDir, float> facing_votes;
        for (auto* e : cluster) facing_votes[e->facing] += e->conf;
        FaceDir dominant = FaceDir::SOUTH;
        float best_vote = 0;
        for (auto& [f, v] : facing_votes) {
            if (v > best_vote) { best_vote = v; dominant = f; }
        }

        int total_blocks = 0;
        for (auto* e : cluster) total_blocks += e->blocks_used;

        BaseCandidate c;
        c.x = bx; c.z = bz;
        c.y_lo = std::max(0, by - 5); c.y_hi = std::min(256, by + 5);
        c.confidence = std::min(1.0f, avg_conf);
        c.facing = dominant;
        c.blocks = {};
        char buf[128];
        snprintf(buf, sizeof(buf), "%d blocks, facing %s, conf %.0f%%",
                 total_blocks, cardinal_name(dominant), avg_conf * 100);
        c.desc = buf;
        bases.push_back(c);
    }

    std::sort(bases.begin(), bases.end(), [](const BaseCandidate& a, const BaseCandidate& b) {
        return a.confidence > b.confidence;
    });

    return bases;
}

FaceDir BaseFinder::infer_camera(FaceDir visible) {
    switch(visible) {
        case FaceDir::NORTH: return FaceDir::SOUTH;
        case FaceDir::SOUTH: return FaceDir::NORTH;
        case FaceDir::EAST: return FaceDir::WEST;
        case FaceDir::WEST: return FaceDir::EAST;
        default: return FaceDir::SOUTH;
    }
}

float BaseFinder::block_size_to_dist(int px) {
    if (px <= 0) return 100.0f;
    return 480.0f / px;
}

void BaseFinder::print_results(const std::vector<BaseCandidate>& bases) {
    printf("\n  BASE COORDINATES\n");

    if (bases.empty()) {
        printf("\n  no bases detected\n");
        return;
    }

    for (int i = 0; i < (int)bases.size(); i++) {
        auto& b = bases[i];
        printf("\n  base #%d\n", i + 1);
        printf("  coords:  X=%d  Z=%d\n", b.x, b.z);
        printf("  y range: %d to %d\n", b.y_lo, b.y_hi);
        printf("  facing:  %s\n", cardinal_name(b.facing));
        printf("  conf:    %.0f%%\n", b.confidence * 100);
        printf("  info:    %s\n", b.desc.c_str());
    }

    auto& best = bases[0];
    printf("\n  to find this base in minecraft:\n");
    printf("  1. press F3 for debug screen\n");
    printf("  2. note your current X, Z\n");
    printf("  3. walk toward X=%d Z=%d\n", best.x, best.z);
    printf("  4. look for blocks facing %s\n", cardinal_name(best.facing));
    printf("  5. base near Y=%d-%d\n", best.y_lo, best.y_hi);
    printf("  tip: /tp @s %d ~ %d\n\n", best.x, best.z);
}
