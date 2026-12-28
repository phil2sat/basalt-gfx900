// Muse Glimmer 1.5 sparse-window and pixel-shuffle layout shared by CPU and HIP.
#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace basalt::vision {
struct MuseGlimmerLayout {
    int grid_w=0, grid_h=0, pool_factor=1, pooled_w=0, pooled_h=0, out_w=0, out_h=0;
    std::vector<int32_t> perm, inv_perm, pos_w, pos_h, window_begin, window_end, ds_perm;
    int patch_tokens() const { return grid_w * grid_h; }
    int pooled_tokens() const { return pooled_w * pooled_h; }
    int output_tokens() const { return out_w * out_h; }
};
inline bool muse_glimmer_layout(int grid_w, int grid_h, int window_side, int pool_factor,
                               MuseGlimmerLayout& out, std::string& err) {
    if (grid_w <= 0 || grid_h <= 0 || window_side <= 0 ||
        (pool_factor != 1 && pool_factor != 2) ||
        grid_w % (2 * pool_factor) != 0 || grid_h % (2 * pool_factor) != 0) {
        err = "Muse Glimmer grid must be positive and divisible by its merge and pooling factors";
        return false;
    }
    const int64_t n64 = (int64_t) grid_w * grid_h;
    if (n64 <= 0 || n64 > (std::numeric_limits<int32_t>::max)()) {
        err = "Muse Glimmer image grid exceeds int32 indexing";
        return false;
    }
    MuseGlimmerLayout next;
    next.grid_w=grid_w; next.grid_h=grid_h; next.pool_factor=pool_factor;
    next.pooled_w=grid_w/pool_factor; next.pooled_h=grid_h/pool_factor;
    next.out_w=next.pooled_w/2; next.out_h=next.pooled_h/2;
    const int n=(int)n64;
    next.perm.reserve((size_t)n); next.inv_perm.resize((size_t)n);
    next.pos_w.resize((size_t)n); next.pos_h.resize((size_t)n);
    next.window_begin.resize((size_t)n); next.window_end.resize((size_t)n);
    for(int wy=0;wy<grid_h;wy+=window_side) for(int wx=0;wx<grid_w;wx+=window_side) {
        const int begin=(int)next.perm.size();
        const int y_end=std::min(grid_h,wy+window_side), x_end=std::min(grid_w,wx+window_side);
        for(int y=wy;y<y_end;++y) for(int x=wx;x<x_end;++x) {
            const int original=y*grid_w+x, row=(int)next.perm.size();
            next.perm.push_back(original); next.inv_perm[(size_t)original]=row;
            next.pos_w[(size_t)row]=x+1; next.pos_h[(size_t)row]=y+1;
            next.window_begin[(size_t)row]=begin; next.window_end[(size_t)row]=-1;
        }
        const int end=(int)next.perm.size();
        for(int row=begin;row<end;++row) next.window_end[(size_t)row]=end;
    }
    next.ds_perm.reserve((size_t)next.pooled_tokens());
    for(int oy=0;oy<next.out_h;++oy) for(int ox=0;ox<next.out_w;++ox)
        for(int ry=0;ry<2;++ry) for(int rx=0;rx<2;++rx)
            next.ds_perm.push_back((oy*2+ry)*next.pooled_w+ox*2+rx);
    if((int)next.perm.size()!=n || (int)next.ds_perm.size()!=next.pooled_tokens()) {
        err="Muse Glimmer layout construction produced an incomplete permutation";
        return false;
    }
    out=std::move(next);
    return true;
}
}  // namespace basalt::vision
