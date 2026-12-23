#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stddef.h>
#define P(T, f) printf(#T "." #f " %zu\n", offsetof(T, f))
int main(void) {
    P(VkComputePipelineCreateInfo, stage); P(VkComputePipelineCreateInfo, layout); P(VkComputePipelineCreateInfo, basePipelineHandle); P(VkComputePipelineCreateInfo, basePipelineIndex);
    P(VkPipelineShaderStageCreateInfo, stage); P(VkPipelineShaderStageCreateInfo, module); P(VkPipelineShaderStageCreateInfo, pName); P(VkPipelineShaderStageCreateInfo, pSpecializationInfo);
    P(VkPipelineLayoutCreateInfo, setLayoutCount); P(VkPipelineLayoutCreateInfo, pSetLayouts); P(VkPipelineLayoutCreateInfo, pushConstantRangeCount); P(VkPipelineLayoutCreateInfo, pPushConstantRanges);
    P(VkShaderModuleCreateInfo, flags); P(VkShaderModuleCreateInfo, codeSize); P(VkShaderModuleCreateInfo, pCode);
    P(VkDescriptorSetLayoutBinding, binding); P(VkDescriptorSetLayoutBinding, descriptorType); P(VkDescriptorSetLayoutBinding, descriptorCount); P(VkDescriptorSetLayoutBinding, stageFlags); P(VkDescriptorSetLayoutBinding, pImmutableSamplers);
    P(VkDescriptorSetLayoutCreateInfo, flags); P(VkDescriptorSetLayoutCreateInfo, bindingCount); P(VkDescriptorSetLayoutCreateInfo, pBindings);
    P(VkDeviceQueueCreateInfo, flags); P(VkDeviceQueueCreateInfo, queueFamilyIndex); P(VkDeviceQueueCreateInfo, queueCount); P(VkDeviceQueueCreateInfo, pQueuePriorities);
    P(VkBufferCreateInfo, flags); P(VkBufferCreateInfo, size); P(VkBufferCreateInfo, usage); P(VkBufferCreateInfo, sharingMode); P(VkBufferCreateInfo, queueFamilyIndexCount); P(VkBufferCreateInfo, pQueueFamilyIndices);
    P(VkCommandBufferAllocateInfo, commandPool); P(VkCommandBufferAllocateInfo, level); P(VkCommandBufferAllocateInfo, commandBufferCount);
    P(VkCommandBufferBeginInfo, flags); P(VkCommandBufferBeginInfo, pInheritanceInfo);
    P(VkDescriptorPoolCreateInfo, flags); P(VkDescriptorPoolCreateInfo, maxSets); P(VkDescriptorPoolCreateInfo, poolSizeCount); P(VkDescriptorPoolCreateInfo, pPoolSizes);
    P(VkDescriptorSetAllocateInfo, descriptorPool); P(VkDescriptorSetAllocateInfo, descriptorSetCount); P(VkDescriptorSetAllocateInfo, pSetLayouts);
    P(VkMemoryAllocateInfo, allocationSize); P(VkMemoryAllocateInfo, memoryTypeIndex);
    P(VkDescriptorBufferInfo, buffer); P(VkDescriptorBufferInfo, offset); P(VkDescriptorBufferInfo, range);
    printf("VkPipelineBindPoint compute=%d stage compute=0x%x\n", VK_PIPELINE_BIND_POINT_COMPUTE, VK_SHADER_STAGE_COMPUTE_BIT);
    return 0;
}
