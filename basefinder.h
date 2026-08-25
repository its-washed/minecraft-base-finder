#pragma once
#include "blockdefs.h"
#include <vector>
#include <string>

const char* cardinal_name(FaceDir f);

struct EstResult {
    int x, z, y;
    float conf;
    FaceDir facing;
    std::string method;
    int blocks_used;
};

class BaseFinder {
public:
    std::vector<BaseCandidate> find(const std::vector<DetectedBlock>& blocks,
                                    int img_w, int img_h, float fov);

private:
    std::vector<EstResult> single_block_est(const std::vector<DetectedBlock>& blocks,
                                            int img_w, int img_h, float fov);
    std::vector<EstResult> multi_block_est(const std::vector<DetectedBlock>& blocks,
                                           int img_w, int img_h, float fov);
    std::vector<BaseCandidate> combine(std::vector<EstResult>& all);
    FaceDir infer_camera(FaceDir visible);
    float block_size_to_dist(int px);
    void print_results(const std::vector<BaseCandidate>& bases);
};
