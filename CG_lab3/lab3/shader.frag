#version 450

layout (location = 0) in vec3 v_world;
layout (location = 1) in vec3 v_normal;
layout (location = 2) in vec2 v_texcoord;

layout (location = 0) out vec4 out_color;

layout (binding = 0, std140) uniform Uniforms {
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

layout (binding = 1) uniform sampler2D albedo_texture;

void main() {
	vec3 N = normalize(v_normal);
	vec3 V = normalize(camera_position.xyz - v_world);
	vec3 base = texture(albedo_texture, v_texcoord).rgb * albedo.rgb;
	vec3 color = ambient.rgb * ambient.w * base;

	float dir_len = length(light_direction.xyz);
	if (dir_len > 1e-4) {
		vec3 L = -light_direction.xyz / dir_len;
		float ndotl = max(dot(N, L), 0.0);
		vec3 radiance = light_color.rgb * light_direction.w;
		color += base * radiance * ndotl;

		vec3 H = L + V;
		float h_len = length(H);
		if (ndotl > 0.0 && h_len > 1e-4) {
			float spec = pow(max(dot(N, H / h_len), 0.0), specular.w);
			color += specular.rgb * radiance * spec;
		}
	}

	out_color = vec4(color, 1.0);
}
