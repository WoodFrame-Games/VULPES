#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char* ctype(VkComponentTypeKHR t) {
    switch (t) {
        case VK_COMPONENT_TYPE_FLOAT16_KHR: return "f16";
        case VK_COMPONENT_TYPE_FLOAT32_KHR: return "f32";
        case VK_COMPONENT_TYPE_FLOAT64_KHR: return "f64";
        case VK_COMPONENT_TYPE_SINT8_KHR: return "i8";
        case VK_COMPONENT_TYPE_UINT8_KHR: return "u8";
        case VK_COMPONENT_TYPE_SINT16_KHR: return "i16";
        case VK_COMPONENT_TYPE_UINT16_KHR: return "u16";
        case VK_COMPONENT_TYPE_SINT32_KHR: return "i32";
        case VK_COMPONENT_TYPE_UINT32_KHR: return "u32";
#ifdef VK_COMPONENT_TYPE_BFLOAT16_KHR
        case VK_COMPONENT_TYPE_BFLOAT16_KHR: return "bf16";
#endif
        default: return "?";
    }
}

int main(void) {
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "probe";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) { printf("instance fail\n"); return 1; }
    uint32_t nd = 1;
    VkPhysicalDevice pd;
    if (vkEnumeratePhysicalDevices(inst, &nd, &pd) != VK_SUCCESS || nd == 0) { printf("no dev\n"); return 1; }
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(pd, &props);
    printf("device: %s api %u.%u\n", props.deviceName, VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion));

    // list cooperative matrix extensions
    uint32_t ec = 0;
    vkEnumerateDeviceExtensionProperties(pd, NULL, &ec, NULL);
    VkExtensionProperties *exts = (VkExtensionProperties*)malloc(ec * sizeof(VkExtensionProperties));
    vkEnumerateDeviceExtensionProperties(pd, NULL, &ec, exts);
    for (uint32_t i = 0; i < ec; i++) {
        if (strstr(exts[i].extensionName, "cooperative")) printf("ext: %s\n", exts[i].extensionName);
    }

    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR fn =
        (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    if (!fn) { printf("no coop getter\n"); return 1; }
    uint32_t count = 0;
    VkResult r = fn(pd, &count, NULL);
    printf("coop props result %d count %u\n", r, count);
    VkCooperativeMatrixPropertiesKHR *cp = (VkCooperativeMatrixPropertiesKHR*)calloc(count, sizeof(*cp));
    for (uint32_t i = 0; i < count; i++) cp[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
    r = fn(pd, &count, cp);
    for (uint32_t i = 0; i < count; i++) {
        printf("M=%u N=%u K=%u A=%s B=%s C=%s R=%s sat=%u\n", cp[i].MSize, cp[i].NSize, cp[i].KSize,
               ctype(cp[i].AType), ctype(cp[i].BType), ctype(cp[i].CType), ctype(cp[i].ResultType), cp[i].saturatingAccumulation);
    }
    return 0;
}


