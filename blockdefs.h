#pragma once
#include <cstdint>
#include <array>
#include <vector>
#include <string>
#include <unordered_map>

struct Color {
    uint8_t r, g, b;
    Color() : r(0), g(0), b(0) {}
    Color(uint8_t r, uint8_t g, uint8_t b) : r(r), g(g), b(b) {}
    float dist(const Color& o) const {
        float dr = (float)r - o.r;
        float dg = (float)g - o.g;
        float db = (float)b - o.b;
        return dr*dr + dg*dg + db*db;
    }
};

struct Vec2 {
    float x, y;
    Vec2() : x(0), y(0) {}
    Vec2(float x, float y) : x(x), y(y) {}
};

enum class FaceDir : uint8_t {
    NORTH, SOUTH, EAST, WEST, UP, DOWN, UNKNOWN
};

inline const char* face_name(FaceDir f) {
    switch(f) {
        case FaceDir::NORTH: return "north";
        case FaceDir::SOUTH: return "south";
        case FaceDir::EAST: return "east";
        case FaceDir::WEST: return "west";
        case FaceDir::UP: return "up";
        case FaceDir::DOWN: return "down";
        default: return "unknown";
    }
}

inline Vec2 face_to_vec(FaceDir f) {
    switch(f) {
        case FaceDir::NORTH: return {0, -1};
        case FaceDir::SOUTH: return {0, 1};
        case FaceDir::EAST: return {1, 0};
        case FaceDir::WEST: return {-1, 0};
        default: return {0, 0};
    }
}

enum class BlockType : uint8_t {
    FURNACE, DISPENSER, DROPPER, OBSERVER, CHEST, HOPPER, PISTON,
    COMPARATOR, REDSTONE_LAMP, RAIL, LOG_OAK,
    BEDROCK, STONE, GRASS, DIRT, PATH_BLOCK, SAND, RED_SAND,
    MYCELIUM, CONCRETE_POWDER, PODZOL, LILY_PAD,
    NONE
};

inline const char* block_name(BlockType t) {
    static const char* names[] = {
        "furnace", "dispenser", "dropper", "observer", "chest", "hopper",
        "piston", "comparator", "redstone_lamp", "rail", "log_oak",
        "bedrock", "stone", "grass", "dirt", "path_block", "sand", "red_sand",
        "mycelium", "concrete_powder", "podzol", "lily_pad", "none"
    };
    return names[static_cast<int>(t)];
}

struct BlockDef {
    BlockType type;
    Color avg_color;
    Color face_colors[6];
    bool directional;
    int symmetry;
};

static const std::vector<BlockDef> BLOCK_DEFS = {
    {BlockType::FURNACE,        {128,128,128}, {{100,95,90},{128,128,128},{110,100,95},{110,100,95},{105,98,92},{105,98,92}}, true, 4},
    {BlockType::DISPENSER,      {130,130,130}, {{100,100,100},{130,130,130},{105,105,105},{105,105,105},{110,110,110},{110,110,110}}, true, 4},
    {BlockType::DROPPER,        {120,115,115}, {{100,100,100},{120,115,115},{105,102,102},{105,102,102},{108,105,105},{108,105,105}}, true, 4},
    {BlockType::OBSERVER,       {100,100,100}, {{110,110,110},{90,90,90},{100,95,95},{100,95,95},{105,100,100},{105,100,100}}, true, 4},
    {BlockType::CHEST,          {145,108,45},  {{130,95,40},{160,120,50},{145,108,45},{145,108,45},{140,105,42},{140,105,42}}, true, 4},
    {BlockType::HOPPER,         {60,60,65},    {{60,60,65},{60,60,65},{60,60,65},{60,60,65},{50,50,55},{50,50,55}}, true, 4},
    {BlockType::PISTON,         {140,120,80},  {{120,100,70},{160,140,100},{130,110,75},{130,110,75},{125,105,72},{125,105,72}}, true, 4},
    {BlockType::COMPARATOR,     {120,100,90},  {{140,40,40},{100,100,100},{120,120,120},{120,120,120},{110,110,110},{110,110,110}}, true, 4},
    {BlockType::REDSTONE_LAMP,  {180,120,40},  {{180,120,40},{180,120,40},{180,120,40},{180,120,40},{180,120,40},{180,120,40}}, false, 1},
    {BlockType::RAIL,           {140,140,140}, {{180,180,180},{180,180,180},{180,180,180},{180,180,180},{100,80,50},{100,80,50}}, true, 4},
    {BlockType::LOG_OAK,        {140,107,60},  {{100,75,40},{100,75,40},{180,140,80},{180,140,80},{180,140,80},{180,140,80}}, true, 4},
    {BlockType::BEDROCK,        {50,50,50},    {{50,50,50},{50,50,50},{50,50,50},{50,50,50},{50,50,50},{50,50,50}}, false, 1},
    {BlockType::STONE,          {125,125,125}, {{125,125,125},{125,125,125},{125,125,125},{125,125,125},{125,125,125},{125,125,125}}, false, 1},
    {BlockType::GRASS,          {90,140,50},   {{90,140,50},{90,140,50},{90,140,50},{90,140,50},{90,140,50},{130,95,55}}, false, 1},
    {BlockType::DIRT,           {130,95,55},   {{130,95,55},{130,95,55},{130,95,55},{130,95,55},{130,95,55},{130,95,55}}, false, 1},
    {BlockType::PATH_BLOCK,     {155,120,65},  {{155,120,65},{155,120,65},{155,120,65},{155,120,65},{155,120,65},{155,120,65}}, false, 1},
    {BlockType::SAND,           {219,211,160}, {{219,211,160},{219,211,160},{219,211,160},{219,211,160},{219,211,160},{219,211,160}}, false, 1},
    {BlockType::RED_SAND,       {190,100,50},  {{190,100,50},{190,100,50},{190,100,50},{190,100,50},{190,100,50},{190,100,50}}, false, 1},
    {BlockType::MYCELIUM,       {140,120,140}, {{140,120,140},{140,120,140},{140,120,140},{140,120,140},{140,120,140},{130,95,55}}, false, 1},
    {BlockType::CONCRETE_POWDER,{180,180,180}, {{180,180,180},{180,180,180},{180,180,180},{180,180,180},{180,180,180},{180,180,180}}, false, 1},
    {BlockType::PODZOL,         {110,85,50},   {{110,85,50},{110,85,50},{110,85,50},{110,85,50},{110,85,50},{130,95,55}}, false, 1},
    {BlockType::LILY_PAD,       {50,120,40},   {{50,120,40},{50,120,40},{50,120,40},{50,120,40},{50,120,40},{50,120,40}}, false, 1},
};

static const BlockDef& get_def(BlockType t) {
    for (auto& d : BLOCK_DEFS) {
        if (d.type == t) return d;
    }
    return BLOCK_DEFS[0];
}

struct DetectedBlock {
    int x, y, w, h;
    BlockType type;
    FaceDir face;
    float confidence;
    Vec2 face_vec;
};

struct BaseCandidate {
    int x, z;
    int y_lo, y_hi;
    float confidence;
    FaceDir facing;
    std::string desc;
    std::vector<DetectedBlock> blocks;
};
