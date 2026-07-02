#include "ge/ge_api_error_codes.h"

namespace ge {
StatusFactory *StatusFactory::Instance() {
    static StatusFactory instance;
    return &instance;
}
}  // namespace ge
