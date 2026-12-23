import trimesh
import pygltflib
from PIL import Image
import base64
import io


def _metallic_roughness_image(metallic_path, roughness_path):
    with Image.open(metallic_path) as image:
        metallic = image.convert("L")
    with Image.open(roughness_path) as image:
        roughness = image.convert("L")
    if metallic.size != roughness.size:
        roughness = roughness.resize(metallic.size)
    # glTF: R = AO (白色), G = roughness, B = metallic
    return Image.merge("RGB", (Image.new("L", metallic.size, 255), roughness, metallic))


def combine_metallic_roughness(metallic_path, roughness_path, output_path):
    """将 metallic 和 roughness 贴图合并并保存。"""
    with _metallic_roughness_image(metallic_path, roughness_path) as combined:
        combined.save(output_path)
    return output_path


def create_glb_with_pbr_materials(obj_path, textures_dict, output_path):
    """
    使用pygltflib创建包含完整PBR材质的GLB文件

    textures_dict = {
        'albedo': 'path/to/albedo.png',
        'metallic': 'path/to/metallic.png',
        'roughness': 'path/to/roughness.png',
        'normal': 'path/to/normal.png',  # 可选
        'ao': 'path/to/ao.png'  # 可选
    }
    """
    # 直接在内存中导出，避免并发的转换共享中间文件。
    mesh = trimesh.load(obj_path)
    gltf = pygltflib.GLTF2.load_from_bytes(mesh.export(file_type="glb"))

    images = []
    textures = []
    texture_indices = {}
    for tex_type in ("albedo", "metallicRoughness", "normal", "ao"):
        if tex_type == "metallicRoughness" and "metallic" in textures_dict and "roughness" in textures_dict:
            with _metallic_roughness_image(textures_dict["metallic"], textures_dict["roughness"]) as combined:
                with io.BytesIO() as buf:
                    combined.save(buf, format="PNG")
                    image_data = buf.getvalue()
            mime_type = "image/png"
        elif textures_dict.get(tex_type):
            with open(textures_dict[tex_type], "rb") as f:
                with Image.open(f) as image:
                    mime_type = Image.MIME[image.format]
                f.seek(0)
                image_data = f.read()
        else:
            continue

        encoded = base64.b64encode(image_data).decode("ascii")
        texture_indices[tex_type] = len(textures)
        textures.append(pygltflib.Texture(source=len(images)))
        images.append(pygltflib.Image(uri=f"data:{mime_type};base64,{encoded}"))

    # 创建PBR材质，按实际写入的纹理索引引用各贴图。
    pbr_metallic_roughness = pygltflib.PbrMetallicRoughness(
        baseColorFactor=[1.0, 1.0, 1.0, 1.0], metallicFactor=1.0, roughnessFactor=1.0
    )
    if "albedo" in texture_indices:
        pbr_metallic_roughness.baseColorTexture = pygltflib.TextureInfo(index=texture_indices["albedo"])
    if "metallicRoughness" in texture_indices:
        pbr_metallic_roughness.metallicRoughnessTexture = pygltflib.TextureInfo(index=texture_indices["metallicRoughness"])

    material = pygltflib.Material(name="PBR_Material", pbrMetallicRoughness=pbr_metallic_roughness)
    if "normal" in texture_indices:
        material.normalTexture = pygltflib.NormalMaterialTexture(index=texture_indices["normal"])
    if "ao" in texture_indices:
        material.occlusionTexture = pygltflib.OcclusionTextureInfo(index=texture_indices["ao"])

    # 更新GLTF
    gltf.images = images
    gltf.textures = textures
    gltf.materials = [material]

    # 确保mesh使用材质
    if gltf.meshes:
        for primitive in gltf.meshes[0].primitives:
            primitive.material = 0

    # 保存最终GLB
    gltf.save(output_path)
    print(f"PBR GLB file saved: {output_path}")


