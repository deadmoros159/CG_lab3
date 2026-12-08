#version 450

layout (location = 0) in vec3 in_position;
layout (location = 1) in vec3 in_normal;
layout (location = 2) in vec2 in_texcoord;

layout (location = 0) out vec3 v_world;
layout (location = 1) out vec3 v_normal;
layout (location = 2) out vec2 v_texcoord;

layout (binding = 0, std140) uniform Uniforms {
	mat4 model;
	mat4 view_projection;
	mat4 normal_matrix;
	vec4 camera_position;
	vec4 light_direction; // xyz — направление лучей, w — интенсивность
	vec4 light_color;
	vec4 ambient;         // rgb, w — интенсивность
	vec4 albedo;          // множитель к цвету текстуры
	vec4 specular;        // rgb, w — степень блика
};

void main() {
	vec4 world = model * vec4(in_position, 1.0);
	gl_Position = view_projection * world;
	v_world = world.xyz;
	v_normal = mat3(normal_matrix) * in_normal;
	v_texcoord = in_texcoord;
}
