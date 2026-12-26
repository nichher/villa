#include "common.hpp"
#include <bit>
#include <cstring>
namespace vcr::distance {
namespace {
// min(value, neighbour + 1) where 255 + 1 never wins: a branch-free, vectorizable saturating step.
inline std::uint8_t step(std::uint8_t value, std::uint8_t neighbour) {
    const auto next=std::uint8_t(neighbour+(neighbour!=255));
    return value<next ? value : next;
}
// First index from i on whose byte differs from the bytes of skip (all 0 or all 255), or extent.
// Eight equal bytes cost one comparison.
inline std::size_t skipBytes(const std::uint8_t* f, std::size_t i, std::size_t extent, std::uint64_t skip) {
    for(std::uint64_t word;i+8<=extent;i+=8) {
        std::memcpy(&word,f+i,8);
        if(word^=skip) return i+std::size_t(std::endian::native==std::endian::big ? std::countl_zero(word) : std::countr_zero(word))/8;
    }
    while(i<extent && f[i]==std::uint8_t(skip)) ++i;
    return i;
}
// detail::line for a row of 0/255, one run [a,b) of foreground at a time. A zero resets both scans,
// so runs do not affect each other: the forward scan counts up from the left end, the backward scan
// from the right end until it no longer lowers a value. An end at the row border starts at 255.
void rowRuns(std::uint8_t* f, std::size_t extent) {
    for(std::size_t a=0;(a=skipBytes(f,a,extent,0))<extent;) {
        const auto b=skipBytes(f,a,extent,~std::uint64_t(0));
        if(a) for(std::size_t q=a,v=1;q<b && v<255;++q,++v) f[q]=std::uint8_t(v);
        if(b<extent) for(std::size_t q=b,v=1;q-->a && v<f[q];++v) f[q]=std::uint8_t(v);
        a=b;
    }
}
}
void manhattan(const std::uint8_t* input, std::uint8_t* output, const std::vector<std::size_t>& shape) {
    const auto n=detail::validate(input,output,shape);
    if (!n) return;
    for (std::size_t i=0;i<n;++i) output[i]=input[i] ? 255 : 0;
    std::size_t stride=1;
    for (std::size_t a=shape.size();a-->0;) {
        const auto extent=shape[a];
        if (stride==1) {
            for(std::size_t i=0;i<n;i+=extent) rowRuns(output+i,extent);
        } else {
            for(std::size_t base=0;base<n;base+=extent*stride) {
                for(std::size_t q=1;q<extent;++q) {
                    auto* row=output+base+q*stride;
                    const auto* previous=row-stride;
                    for(std::size_t i=0;i<stride;++i) row[i]=step(row[i],previous[i]);
                }
                for(std::size_t q=extent-1;q-->0;) {
                    auto* row=output+base+q*stride;
                    const auto* next=row+stride;
                    for(std::size_t i=0;i<stride;++i) row[i]=step(row[i],next[i]);
                }
            }
        }
        stride*=extent;
    }
}
}
