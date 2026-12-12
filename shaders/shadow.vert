#version 450

layout(location = 0) in vec3 inPos;

layout(set = 0, binding = 0, std140) uniform SceneUniforms {
    mat4 view;
    mat4 proj;
    mat4 lightSpaceMatrix;
    vec4 cameraPos;
    vec4 ambient;
    ivec4 lightCounts;
} scene;

layout(set = 1, binding = 0, std140) uniform ModelData {
    mat4 model;
    mat4 normalMatrix;
    vec4 specColor;
    vec4 params;
} model;

void main() {
    gl_Position = scene.lightSpaceMatrix * model.model * vec4(inPos, 1.0);
}