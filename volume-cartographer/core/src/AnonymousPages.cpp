#include "vc/core/util/AnonymousPages.hpp"

#if defined(_WIN32)
#  include <process.h>
#else
#  include <unistd.h>
#endif

namespace vc::pages {

int pid()
{
#if defined(_WIN32)
    return ::_getpid();
#else
    return static_cast<int>(::getpid());
#endif
}

}  // namespace vc::pages
