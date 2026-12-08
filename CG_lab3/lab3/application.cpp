#include "application.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#include <imgui.h>
#include <vk_mem_alloc.h>
#include <vulkan/vulkan.h>

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wcast-qual"
#pragma GCC diagnostic ignored "-Wsign-compare"
#endif
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace application {
namespace {

// Лабораторная №3, вариант 5, базовая часть (оценка 3).
// Одна текстура альбедо на UV-сферы из лабораторной №2.
// Вершины и индексы лежат в памяти GPU: staging-буфер и vkCmdCopyBuffer.
// Все объекты делят один descriptor set: динамический UBO и один sampler.

constexpr const char* k_texture_path = "textures/albedo.bmp";
constexpr uint32_t k_object_count = 3;

struct vec2 {
	float x, y;
};

struct vec3 {
	float x, y, z;
};

struct vec4 {
	float x, y, z, w;
};

struct mat4 {
	float m[16]{};
};

struct Vertex {
	vec3 position;
	vec3 normal;
	vec2 texcoord;
};

struct Uniforms {
	mat4 model;
	mat4 view_projection;
	mat4 normal_matrix;
	vec4 camera_position;
	vec4 light_direction;
	vec4 light_color;
	vec4 ambient;
	vec4 albedo;
	vec4 specular;
};

static_assert(sizeof(Uniforms) == 288, "Uniforms must match std140");

struct Mesh {
	VkBuffer vertex_buffer = VK_NULL_HANDLE;
	VmaAllocation vertex_allocation = VK_NULL_HANDLE;
	VkBuffer index_buffer = VK_NULL_HANDLE;
	VmaAllocation index_allocation = VK_NULL_HANDLE;
	uint32_t index_count = 0;
	uint32_t vertex_count = 0;
};

struct Texture {
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
	VkSampler sampler = VK_NULL_HANDLE;
	int width = 0;
	int height = 0;
};

struct UploadCommands {
	VkCommandPool pool = VK_NULL_HANDLE;
	VkCommandBuffer command = VK_NULL_HANDLE;
};

constexpr vec3 k_object_offset[k_object_count] = {
	{-2.5f, 0.0f, 0.0f},
	{0.0f, 0.0f, 0.0f},
	{2.5f, 0.0f, 0.0f},
};

mat4 identity() {
	mat4 r{};
	r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
	return r;
}

mat4 mul(const mat4& a, const mat4& b) {
	mat4 r{};
	for (int col = 0; col < 4; ++col) {
		for (int row = 0; row < 4; ++row) {
			float sum = 0.0f;
			for (int k = 0; k < 4; ++k) {
				sum += a.m[k * 4 + row] * b.m[col * 4 + k];
			}
			r.m[col * 4 + row] = sum;
		}
	}
	return r;
}

mat4 translation(vec3 t) {
	mat4 r = identity();
	r.m[12] = t.x;
	r.m[13] = t.y;
	r.m[14] = t.z;
	return r;
}

mat4 scaling(vec3 s) {
	mat4 r{};
	r.m[0] = s.x;
	r.m[5] = s.y;
	r.m[10] = s.z;
	r.m[15] = 1.0f;
	return r;
}

mat4 rotation_axis(vec3 axis, float radians) {
	const float len = std::sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z);
	if (len < 1e-6f) {
		return identity();
	}
	axis.x /= len;
	axis.y /= len;
	axis.z /= len;

	const float c = std::cos(radians);
	const float s = std::sin(radians);
	const float ic = 1.0f - c;

	mat4 r = identity();
	r.m[0] = axis.x * axis.x * ic + c;
	r.m[1] = axis.x * axis.y * ic + axis.z * s;
	r.m[2] = axis.x * axis.z * ic - axis.y * s;
	r.m[4] = axis.y * axis.x * ic - axis.z * s;
	r.m[5] = axis.y * axis.y * ic + c;
	r.m[6] = axis.y * axis.z * ic + axis.x * s;
	r.m[8] = axis.z * axis.x * ic + axis.y * s;
	r.m[9] = axis.z * axis.y * ic - axis.x * s;
	r.m[10] = axis.z * axis.z * ic + c;
	return r;
}

mat4 perspective(float fov_deg, float aspect, float near_plane, float far_plane) {
	const float cot = 1.0f / std::tan(fov_deg * float(M_PI) / 360.0f);
	mat4 r{};
	r.m[0] = cot / aspect;
	r.m[5] = cot;
	r.m[10] = far_plane / (far_plane - near_plane);
	r.m[11] = 1.0f;
	r.m[14] = (-near_plane * far_plane) / (far_plane - near_plane);
	return r;
}

float to_radians(float degrees) {
	return degrees * float(M_PI) / 180.0f;
}

float dot(vec3 a, vec3 b) {
	return a.x * b.x + a.y * b.y + a.z * b.z;
}

vec3 cross(vec3 a, vec3 b) {
	return {
		a.y * b.z - a.z * b.y,
		a.z * b.x - a.x * b.z,
		a.x * b.y - a.y * b.x,
	};
}

vec3 normalize(vec3 v) {
	const float len = std::sqrt(dot(v, v));
	if (len < 1e-6f) {
		return {0.0f, 0.0f, 1.0f};
	}
	return {v.x / len, v.y / len, v.z / len};
}

// Камера смотрит в +Z при нулевых углах: так устроена проекция из первой лабораторной.
mat4 camera_view(vec3 eye, float yaw_deg, float pitch_deg, float roll_deg) {
	const float yaw = to_radians(yaw_deg);
	const float pitch = to_radians(pitch_deg);
	const float roll = to_radians(roll_deg);

	const vec3 forward = normalize({
		std::sin(yaw) * std::cos(pitch),
		std::sin(pitch),
		std::cos(yaw) * std::cos(pitch),
	});

	vec3 right = cross({0.0f, 1.0f, 0.0f}, forward);
	if (dot(right, right) < 1e-6f) {
		right = {1.0f, 0.0f, 0.0f};
	}
	right = normalize(right);
	vec3 up = normalize(cross(forward, right));

	const float c = std::cos(roll);
	const float s = std::sin(roll);
	const vec3 rolled_right = {
		right.x * c + up.x * s,
		right.y * c + up.y * s,
		right.z * c + up.z * s,
	};
	const vec3 rolled_up = {
		up.x * c - right.x * s,
		up.y * c - right.y * s,
		up.z * c - right.z * s,
	};
	right = normalize(rolled_right);
	up = normalize(rolled_up);

	mat4 view = identity();
	view.m[0] = right.x;
	view.m[1] = up.x;
	view.m[2] = forward.x;
	view.m[4] = right.y;
	view.m[5] = up.y;
	view.m[6] = forward.y;
	view.m[8] = right.z;
	view.m[9] = up.z;
	view.m[10] = forward.z;
	view.m[12] = -dot(right, eye);
	view.m[13] = -dot(up, eye);
	view.m[14] = -dot(forward, eye);
	return view;
}

mat4 normal_matrix_from_model(const mat4& model) {
	const float a00 = model.m[0], a10 = model.m[1], a20 = model.m[2];
	const float a01 = model.m[4], a11 = model.m[5], a21 = model.m[6];
	const float a02 = model.m[8], a12 = model.m[9], a22 = model.m[10];

	const float c00 = a11 * a22 - a12 * a21;
	const float c01 = a12 * a20 - a10 * a22;
	const float c02 = a10 * a21 - a11 * a20;
	const float det = a00 * c00 + a01 * c01 + a02 * c02;

	mat4 n = identity();
	if (std::fabs(det) < 1e-8f) {
		return n;
	}
	const float inv_det = 1.0f / det;

	const float i00 = c00 * inv_det;
	const float i01 = (a02 * a21 - a01 * a22) * inv_det;
	const float i02 = (a01 * a12 - a02 * a11) * inv_det;
	const float i10 = c01 * inv_det;
	const float i11 = (a00 * a22 - a02 * a20) * inv_det;
	const float i12 = (a02 * a10 - a00 * a12) * inv_det;
	const float i20 = c02 * inv_det;
	const float i21 = (a01 * a20 - a00 * a21) * inv_det;
	const float i22 = (a00 * a11 - a01 * a10) * inv_det;

	n.m[0] = i00;
	n.m[1] = i01;
	n.m[2] = i02;
	n.m[4] = i10;
	n.m[5] = i11;
	n.m[6] = i12;
	n.m[8] = i20;
	n.m[9] = i21;
	n.m[10] = i22;
	return n;
}

bool create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, const void* data,
		VkBuffer& buffer, VmaAllocation& allocation, void** mapped_out = nullptr) {
	auto& ctx = graphics::internal::context;

	const VkBufferCreateInfo buffer_info{
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	const VmaAllocationCreateInfo alloc_info{
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
			VMA_ALLOCATION_CREATE_MAPPED_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};

	VmaAllocationInfo mapped{};
	if (vmaCreateBuffer(ctx.allocator, &buffer_info, &alloc_info, &buffer, &allocation, &mapped) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan buffer\n";
		return false;
	}

	if (data != nullptr) {
		std::memcpy(mapped.pMappedData, data, static_cast<size_t>(size));
	}
	if (mapped_out != nullptr) {
		*mapped_out = mapped.pMappedData;
	}
	return true;
}

bool create_device_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
		VkBuffer& buffer, VmaAllocation& allocation) {
	auto& ctx = graphics::internal::context;

	const VkBufferCreateInfo buffer_info{
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	const VmaAllocationCreateInfo alloc_info{
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
	};
	if (vmaCreateBuffer(ctx.allocator, &buffer_info, &alloc_info, &buffer, &allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create GPU buffer\n";
		return false;
	}
	return true;
}

bool begin_upload(UploadCommands& upload) {
	auto& ctx = graphics::internal::context;
	const VkCommandPoolCreateInfo pool_info{
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
		.queueFamilyIndex = ctx.graphics_queue_index,
	};
	if (vkCreateCommandPool(ctx.device, &pool_info, nullptr, &upload.pool) != VK_SUCCESS) {
		std::cerr << "Failed to create upload command pool\n";
		return false;
	}

	const VkCommandBufferAllocateInfo alloc{
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = upload.pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	if (vkAllocateCommandBuffers(ctx.device, &alloc, &upload.command) != VK_SUCCESS) {
		std::cerr << "Failed to allocate upload command buffer\n";
		vkDestroyCommandPool(ctx.device, upload.pool, nullptr);
		upload.pool = VK_NULL_HANDLE;
		return false;
	}

	const VkCommandBufferBeginInfo begin{
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	if (vkBeginCommandBuffer(upload.command, &begin) != VK_SUCCESS) {
		std::cerr << "Failed to begin upload command buffer\n";
		vkDestroyCommandPool(ctx.device, upload.pool, nullptr);
		upload.pool = VK_NULL_HANDLE;
		return false;
	}
	return true;
}

bool finish_upload(UploadCommands& upload) {
	auto& ctx = graphics::internal::context;
	bool ok = vkEndCommandBuffer(upload.command) == VK_SUCCESS;
	if (ok) {
		const VkSubmitInfo submit{
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
			.commandBufferCount = 1,
			.pCommandBuffers = &upload.command,
		};
		ok = vkQueueSubmit(ctx.graphics_queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS &&
			vkQueueWaitIdle(ctx.graphics_queue) == VK_SUCCESS;
	}
	vkDestroyCommandPool(ctx.device, upload.pool, nullptr);
	upload.pool = VK_NULL_HANDLE;
	upload.command = VK_NULL_HANDLE;
	if (!ok) {
		std::cerr << "Failed to submit GPU upload\n";
	}
	return ok;
}

VkShaderModule load_shader(const char* path) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) {
		std::cerr << "Failed to open shader file: " << path << '\n';
		return VK_NULL_HANDLE;
	}

	const size_t size = static_cast<size_t>(file.tellg());
	std::vector<uint32_t> code(size / sizeof(uint32_t));
	file.seekg(0);
	file.read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(size));

	const VkShaderModuleCreateInfo info{
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = size,
		.pCode = code.data(),
	};

	VkShaderModule module = VK_NULL_HANDLE;
	if (vkCreateShaderModule(graphics::internal::context.device, &info, nullptr, &module) != VK_SUCCESS) {
		std::cerr << "Failed to create shader module: " << path << '\n';
		return VK_NULL_HANDLE;
	}
	return module;
}

// Копирует вершины и индексы в буферы с памятью устройства и отпускает staging.
bool upload_mesh(Mesh& mesh, const std::vector<Vertex>& vertices, const std::vector<uint32_t>& indices) {
	auto& ctx = graphics::internal::context;
	const VkDeviceSize vertex_bytes = vertices.size() * sizeof(Vertex);
	const VkDeviceSize index_bytes = indices.size() * sizeof(uint32_t);

	VkBuffer vertex_staging = VK_NULL_HANDLE;
	VmaAllocation vertex_staging_alloc = VK_NULL_HANDLE;
	VkBuffer index_staging = VK_NULL_HANDLE;
	VmaAllocation index_staging_alloc = VK_NULL_HANDLE;

	auto destroy_staging = [&]() {
		if (vertex_staging != VK_NULL_HANDLE) {
			vmaDestroyBuffer(ctx.allocator, vertex_staging, vertex_staging_alloc);
			vertex_staging = VK_NULL_HANDLE;
		}
		if (index_staging != VK_NULL_HANDLE) {
			vmaDestroyBuffer(ctx.allocator, index_staging, index_staging_alloc);
			index_staging = VK_NULL_HANDLE;
		}
	};

	if (!create_buffer(vertex_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, vertices.data(),
			vertex_staging, vertex_staging_alloc) ||
		!create_buffer(index_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, indices.data(),
			index_staging, index_staging_alloc)) {
		destroy_staging();
		return false;
	}
	vmaFlushAllocation(ctx.allocator, vertex_staging_alloc, 0, vertex_bytes);
	vmaFlushAllocation(ctx.allocator, index_staging_alloc, 0, index_bytes);

	if (!create_device_buffer(vertex_bytes,
			VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
			mesh.vertex_buffer, mesh.vertex_allocation) ||
		!create_device_buffer(index_bytes,
			VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
			mesh.index_buffer, mesh.index_allocation)) {
		destroy_staging();
		return false;
	}

	UploadCommands upload{};
	if (!begin_upload(upload)) {
		destroy_staging();
		return false;
	}

	const VkBufferCopy vertex_region{.size = vertex_bytes};
	const VkBufferCopy index_region{.size = index_bytes};
	vkCmdCopyBuffer(upload.command, vertex_staging, mesh.vertex_buffer, 1, &vertex_region);
	vkCmdCopyBuffer(upload.command, index_staging, mesh.index_buffer, 1, &index_region);

	const VkBufferMemoryBarrier barriers[] = {
		{
			.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
			.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.buffer = mesh.vertex_buffer,
			.size = VK_WHOLE_SIZE,
		},
		{
			.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
			.dstAccessMask = VK_ACCESS_INDEX_READ_BIT,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.buffer = mesh.index_buffer,
			.size = VK_WHOLE_SIZE,
		},
	};
	vkCmdPipelineBarrier(upload.command,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
		0, 0, nullptr, 2, barriers, 0, nullptr);

	const bool ok = finish_upload(upload);
	destroy_staging();
	if (!ok) {
		return false;
	}

	mesh.vertex_count = uint32_t(vertices.size());
	mesh.index_count = uint32_t(indices.size());
	return true;
}

Mesh create_uv_sphere(float radius, uint32_t stacks, uint32_t slices) {
	std::vector<Vertex> vertices;
	vertices.reserve((stacks + 1) * (slices + 1));

	for (uint32_t stack = 0; stack <= stacks; ++stack) {
		const float v = float(stack) / float(stacks);
		const float phi = float(M_PI) * v;
		const float sin_phi = std::sin(phi);
		const float cos_phi = std::cos(phi);

		for (uint32_t slice = 0; slice <= slices; ++slice) {
			const float u = float(slice) / float(slices);
			const float theta = 2.0f * float(M_PI) * u;

			const vec3 position{
				radius * sin_phi * std::cos(theta),
				radius * cos_phi,
				radius * sin_phi * std::sin(theta),
			};
			vertices.push_back(Vertex{
				.position = position,
				.normal = {position.x / radius, position.y / radius, position.z / radius},
				.texcoord = {u, v},
			});
		}
	}

	std::vector<uint32_t> indices;
	const uint32_t stride = slices + 1;
	for (uint32_t stack = 0; stack < stacks; ++stack) {
		for (uint32_t slice = 0; slice < slices; ++slice) {
			const uint32_t i0 = stack * stride + slice;
			const uint32_t i1 = i0 + stride;
			const uint32_t i2 = i0 + 1;
			const uint32_t i3 = i1 + 1;
			indices.push_back(i0);
			indices.push_back(i2);
			indices.push_back(i3);
			indices.push_back(i0);
			indices.push_back(i3);
			indices.push_back(i1);
		}
	}

	Mesh mesh{};
	if (!upload_mesh(mesh, vertices, indices)) {
		return {};
	}
	return mesh;
}

bool load_texture(const char* path, Texture& texture) {
	int channels = 0;
	stbi_uc* pixels = stbi_load(path, &texture.width, &texture.height, &channels, 4);
	if (pixels == nullptr) {
		std::cerr << "Failed to load image: " << path << " (" << stbi_failure_reason() << ")\n";
		return false;
	}

	auto& ctx = graphics::internal::context;
	const VkDeviceSize byte_size = VkDeviceSize(texture.width) * VkDeviceSize(texture.height) * 4;
	const VkImageSubresourceRange range{
		.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
		.baseMipLevel = 0,
		.levelCount = 1,
		.baseArrayLayer = 0,
		.layerCount = 1,
	};

	const VkImageCreateInfo image_info{
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_SRGB,
		.extent = {uint32_t(texture.width), uint32_t(texture.height), 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	const VmaAllocationCreateInfo image_alloc{
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
	};
	if (vmaCreateImage(ctx.allocator, &image_info, &image_alloc,
			&texture.image, &texture.allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create texture image\n";
		stbi_image_free(pixels);
		return false;
	}

	VkBuffer staging = VK_NULL_HANDLE;
	VmaAllocation staging_alloc = VK_NULL_HANDLE;
	if (!create_buffer(byte_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, pixels, staging, staging_alloc)) {
		stbi_image_free(pixels);
		return false;
	}
	stbi_image_free(pixels);
	vmaFlushAllocation(ctx.allocator, staging_alloc, 0, byte_size);

	UploadCommands upload{};
	if (!begin_upload(upload)) {
		vmaDestroyBuffer(ctx.allocator, staging, staging_alloc);
		return false;
	}

	const VkImageMemoryBarrier to_transfer{
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = 0,
		.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = texture.image,
		.subresourceRange = range,
	};
	vkCmdPipelineBarrier(upload.command,
		VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
		0, 0, nullptr, 0, nullptr, 1, &to_transfer);

	const VkBufferImageCopy copy{
		.imageSubresource = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.mipLevel = 0,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
		.imageExtent = {uint32_t(texture.width), uint32_t(texture.height), 1},
	};
	vkCmdCopyBufferToImage(upload.command, staging, texture.image,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

	const VkImageMemoryBarrier to_shader{
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = texture.image,
		.subresourceRange = range,
	};
	vkCmdPipelineBarrier(upload.command,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
		0, 0, nullptr, 0, nullptr, 1, &to_shader);

	const bool copied = finish_upload(upload);
	vmaDestroyBuffer(ctx.allocator, staging, staging_alloc);
	if (!copied) {
		return false;
	}

	const VkImageViewCreateInfo view_info{
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = texture.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_SRGB,
		.subresourceRange = range,
	};
	if (vkCreateImageView(ctx.device, &view_info, nullptr, &texture.view) != VK_SUCCESS) {
		std::cerr << "Failed to create texture view\n";
		return false;
	}

	const VkSamplerCreateInfo sampler_info{
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.maxLod = 0.0f,
	};
	if (vkCreateSampler(ctx.device, &sampler_info, nullptr, &texture.sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create sampler\n";
		return false;
	}
	return true;
}

Mesh sphere{};
Texture albedo_texture{};

VkShaderModule vert_module = VK_NULL_HANDLE;
VkShaderModule frag_module = VK_NULL_HANDLE;

VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

VkBuffer uniform_buffer = VK_NULL_HANDLE;
VmaAllocation uniform_allocation = VK_NULL_HANDLE;
void* uniform_mapped = nullptr;
VkDeviceSize uniform_stride = sizeof(Uniforms);

vec3 position{0.0f, 0.0f, 0.0f};
vec3 rotation_deg{0.0f, 0.0f, 0.0f};
vec3 scale{1.0f, 1.0f, 1.0f};

vec3 camera_position{0.0f, 0.8f, -7.5f};
float camera_yaw = 0.0f;
float camera_pitch = 0.0f;
float camera_roll = 0.0f;
float fov = 60.0f;

vec3 light_direction{0.35f, -0.85f, 0.4f};
vec3 light_color{1.0f, 0.98f, 0.92f};
float light_intensity = 1.0f;

vec3 ambient_color{0.18f, 0.20f, 0.26f};
float ambient_intensity = 0.45f;

vec3 albedo{1.0f, 1.0f, 1.0f};
vec3 specular_color{1.0f, 1.0f, 1.0f};
float shininess = 48.0f;

} // namespace

bool initialize() {
	auto& ctx = graphics::internal::context;

	vert_module = load_shader("./shaders/shader.vert.spv");
	frag_module = load_shader("./shaders/shader.frag.spv");
	if (vert_module == VK_NULL_HANDLE || frag_module == VK_NULL_HANDLE) {
		return false;
	}

	VkPhysicalDeviceProperties device_properties{};
	vkGetPhysicalDeviceProperties(ctx.physical_device, &device_properties);
	const VkDeviceSize alignment = device_properties.limits.minUniformBufferOffsetAlignment;
	uniform_stride = sizeof(Uniforms);
	if (alignment > 1) {
		uniform_stride = (uniform_stride + alignment - 1) & ~(alignment - 1);
	}

	const VkDescriptorSetLayoutBinding bindings[] = {
		{
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
	};
	const VkDescriptorSetLayoutCreateInfo layout_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 2,
		.pBindings = bindings,
	};
	if (vkCreateDescriptorSetLayout(ctx.device, &layout_info, nullptr, &set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor set layout\n";
		return false;
	}

	const VkDescriptorPoolSize pool_sizes[] = {
		{.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .descriptorCount = 1},
		{.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1},
	};
	const VkDescriptorPoolCreateInfo pool_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1,
		.poolSizeCount = 2,
		.pPoolSizes = pool_sizes,
	};
	if (vkCreateDescriptorPool(ctx.device, &pool_info, nullptr, &descriptor_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor pool\n";
		return false;
	}

	sphere = create_uv_sphere(1.0f, 24, 32);
	if (sphere.vertex_buffer == VK_NULL_HANDLE) {
		return false;
	}
	if (!load_texture(k_texture_path, albedo_texture)) {
		return false;
	}

	// UBO остаётся видимым с CPU: его перезаписывают каждый кадр.
	// Внутри — массив из k_object_count структур, выровненных под dynamic offset.
	if (!create_buffer(uniform_stride * k_object_count, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, nullptr,
			uniform_buffer, uniform_allocation, &uniform_mapped)) {
		return false;
	}

	const VkDescriptorSetAllocateInfo alloc_info{
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &set_layout,
	};
	if (vkAllocateDescriptorSets(ctx.device, &alloc_info, &descriptor_set) != VK_SUCCESS) {
		std::cerr << "Failed to allocate descriptor set\n";
		return false;
	}

	const VkDescriptorBufferInfo buffer_info{
		.buffer = uniform_buffer,
		.offset = 0,
		.range = sizeof(Uniforms),
	};
	const VkDescriptorImageInfo image_info{
		.sampler = albedo_texture.sampler,
		.imageView = albedo_texture.view,
		.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	};
	const VkWriteDescriptorSet writes[] = {
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = descriptor_set,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.pBufferInfo = &buffer_info,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = descriptor_set,
			.dstBinding = 1,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo = &image_info,
		},
	};
	vkUpdateDescriptorSets(ctx.device, 2, writes, 0, nullptr);

	const VkPipelineLayoutCreateInfo pipeline_layout_info{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &set_layout,
	};
	if (vkCreatePipelineLayout(ctx.device, &pipeline_layout_info, nullptr, &pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create pipeline layout\n";
		return false;
	}

	const VkPipelineShaderStageCreateInfo stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vert_module,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = frag_module,
			.pName = "main",
		},
	};

	const VkVertexInputBindingDescription vertex_binding{
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};
	const VkVertexInputAttributeDescription vertex_attrs[] = {
		{.location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, position)},
		{.location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, normal)},
		{.location = 2, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT, .offset = offsetof(Vertex, texcoord)},
	};
	const VkPipelineVertexInputStateCreateInfo vertex_input{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount = 3,
		.pVertexAttributeDescriptions = vertex_attrs,
	};

	const VkPipelineInputAssemblyStateCreateInfo input_assembly{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};

	const VkPipelineRasterizationStateCreateInfo raster{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_CLOCKWISE,
		.lineWidth = 1.0f,
	};

	const VkPipelineMultisampleStateCreateInfo multisample{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};

	VkViewport viewport{
		.x = 0.0f,
		.y = 0.0f,
		.width = float(ctx.swapchain_extent.width),
		.height = float(ctx.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	VkRect2D scissor{.offset = {0, 0}, .extent = ctx.swapchain_extent};
	const VkPipelineViewportStateCreateInfo viewport_state{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.pViewports = &viewport,
		.scissorCount = 1,
		.pScissors = &scissor,
	};

	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};
	const VkPipelineDynamicStateCreateInfo dynamic_state{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dynamic_states,
	};

	const VkPipelineDepthStencilStateCreateInfo depth{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
	};

	const VkPipelineColorBlendAttachmentState blend_attachment{
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
			VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};
	const VkPipelineColorBlendStateCreateInfo blend{
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &blend_attachment,
	};

	const VkGraphicsPipelineCreateInfo pipeline_info{
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &raster,
		.pMultisampleState = &multisample,
		.pDepthStencilState = &depth,
		.pColorBlendState = &blend,
		.pDynamicState = &dynamic_state,
		.layout = pipeline_layout,
		.renderPass = ctx.render_pass,
	};
	if (vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline) != VK_SUCCESS) {
		std::cerr << "Failed to create graphics pipeline\n";
		return false;
	}
	return true;
}

void shutdown() {
	auto& ctx = graphics::internal::context;
	vkQueueWaitIdle(ctx.graphics_queue);

	vmaDestroyBuffer(ctx.allocator, sphere.vertex_buffer, sphere.vertex_allocation);
	vmaDestroyBuffer(ctx.allocator, sphere.index_buffer, sphere.index_allocation);
	vmaDestroyBuffer(ctx.allocator, uniform_buffer, uniform_allocation);
	vkDestroySampler(ctx.device, albedo_texture.sampler, nullptr);
	vkDestroyImageView(ctx.device, albedo_texture.view, nullptr);
	vmaDestroyImage(ctx.allocator, albedo_texture.image, albedo_texture.allocation);

	vkDestroyPipeline(ctx.device, pipeline, nullptr);
	vkDestroyPipelineLayout(ctx.device, pipeline_layout, nullptr);
	vkDestroyDescriptorPool(ctx.device, descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
	vkDestroyShaderModule(ctx.device, frag_module, nullptr);
	vkDestroyShaderModule(ctx.device, vert_module, nullptr);
}

void update(double /*time*/) {
	ImGui::Begin("Lab 3, variant 5 (grade 3)");
	ImGui::Text("UV-sphere: %u vertices, %u indices", sphere.vertex_count, sphere.index_count);
	ImGui::Text("%u objects, one mesh in VRAM, one descriptor set", k_object_count);
	ImGui::Text("Dynamic UBO stride: %u bytes", uint32_t(uniform_stride));

	ImGui::SeparatorText("Texture");
	ImGui::Text("File: %s", k_texture_path);
	ImGui::Text("Size: %d x %d", albedo_texture.width, albedo_texture.height);
	ImGui::TextUnformatted("Single albedo texture, linear sampler");

	ImGui::SeparatorText("Camera");
	ImGui::DragFloat3("Position", &camera_position.x, 0.05f);
	ImGui::SliderFloat("Yaw", &camera_yaw, -180.0f, 180.0f);
	ImGui::SliderFloat("Pitch", &camera_pitch, -89.0f, 89.0f);
	ImGui::SliderFloat("Roll", &camera_roll, -180.0f, 180.0f);
	ImGui::SliderFloat("FOV", &fov, 20.0f, 120.0f);

	ImGui::SeparatorText("Directional light");
	ImGui::DragFloat3("Direction", &light_direction.x, 0.02f);
	ImGui::ColorEdit3("Light color", &light_color.x);
	ImGui::SliderFloat("Light intensity", &light_intensity, 0.0f, 5.0f);

	ImGui::SeparatorText("Ambient");
	ImGui::ColorEdit3("Ambient color", &ambient_color.x);
	ImGui::SliderFloat("Ambient intensity", &ambient_intensity, 0.0f, 1.0f);

	ImGui::SeparatorText("Material");
	ImGui::ColorEdit3("Albedo tint", &albedo.x);
	ImGui::ColorEdit3("Specular color", &specular_color.x);
	ImGui::SliderFloat("Shininess", &shininess, 1.0f, 256.0f);

	ImGui::SeparatorText("Model");
	ImGui::DragFloat3("Model position", &position.x, 0.05f);
	ImGui::DragFloat3("Model rotation", &rotation_deg.x, 0.5f);
	ImGui::DragFloat3("Model scale", &scale.x, 0.02f, 0.05f, 5.0f);
	ImGui::End();

	const auto& extent = graphics::internal::context.swapchain_extent;
	const float aspect = extent.height == 0 ? 1.0f : float(extent.width) / float(extent.height);
	const mat4 view = camera_view(camera_position, camera_yaw, camera_pitch, camera_roll);
	const mat4 view_projection = mul(perspective(fov, aspect, 0.01f, 100.0f), view);
	const mat4 spin = mul(rotation_axis({0.0f, 1.0f, 0.0f}, to_radians(rotation_deg.y)),
		mul(rotation_axis({1.0f, 0.0f, 0.0f}, to_radians(rotation_deg.x)),
		mul(rotation_axis({0.0f, 0.0f, 1.0f}, to_radians(rotation_deg.z)),
			scaling(scale))));

	auto* bytes = static_cast<unsigned char*>(uniform_mapped);
	for (uint32_t i = 0; i < k_object_count; ++i) {
		const vec3 placed{
			position.x + k_object_offset[i].x,
			position.y + k_object_offset[i].y,
			position.z + k_object_offset[i].z,
		};
		const mat4 model = mul(translation(placed), spin);
		const Uniforms uniforms{
			.model = model,
			.view_projection = view_projection,
			.normal_matrix = normal_matrix_from_model(model),
			.camera_position = {camera_position.x, camera_position.y, camera_position.z, 1.0f},
			.light_direction = {light_direction.x, light_direction.y, light_direction.z, light_intensity},
			.light_color = {light_color.x, light_color.y, light_color.z, 1.0f},
			.ambient = {ambient_color.x, ambient_color.y, ambient_color.z, ambient_intensity},
			.albedo = {albedo.x, albedo.y, albedo.z, 1.0f},
			.specular = {specular_color.x, specular_color.y, specular_color.z, shininess},
		};
		std::memcpy(bytes + i * uniform_stride, &uniforms, sizeof(uniforms));
	}
	vmaFlushAllocation(graphics::internal::context.allocator, uniform_allocation, 0, VK_WHOLE_SIZE);
}

void render(const graphics::internal::FrameData& fd) {
	auto& ctx = graphics::internal::context;
	VkCommandBuffer cmd = fd.command_buffer;

	vkResetCommandBuffer(cmd, 0);
	const VkCommandBufferBeginInfo begin{
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(cmd, &begin);

	VkClearValue clears[2]{};
	clears[0].color = {{0.05f, 0.05f, 0.07f, 1.0f}};
	clears[1].depthStencil = {1.0f, 0};

	const VkRenderPassBeginInfo rp{
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = ctx.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = {.offset = {0, 0}, .extent = ctx.swapchain_extent},
		.clearValueCount = 2,
		.pClearValues = clears,
	};
	vkCmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);

	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

	const VkViewport viewport{
		.x = 0.0f,
		.y = 0.0f,
		.width = float(ctx.swapchain_extent.width),
		.height = float(ctx.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	const VkRect2D scissor{.offset = {0, 0}, .extent = ctx.swapchain_extent};
	vkCmdSetViewport(cmd, 0, 1, &viewport);
	vkCmdSetScissor(cmd, 0, 1, &scissor);

	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(cmd, 0, 1, &sphere.vertex_buffer, &offset);
	vkCmdBindIndexBuffer(cmd, sphere.index_buffer, 0, VK_INDEX_TYPE_UINT32);

	for (uint32_t i = 0; i < k_object_count; ++i) {
		// Сдвиг выбирает структуру свойств i-й модели внутри одного динамического UBO.
		const uint32_t dynamic_offset = uint32_t(i * uniform_stride);
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
			0, 1, &descriptor_set, 1, &dynamic_offset);
		vkCmdDrawIndexed(cmd, sphere.index_count, 1, 0, 0, 0);
	}

	vkCmdEndRenderPass(cmd);
	vkEndCommandBuffer(cmd);
}

} // namespace application
