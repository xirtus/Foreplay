// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Offline pose fixtures and neutral GLB previews for OpenRigLogic 13.5.2.
// Copyright for input assets remains with their licensors.

#include <riglogic/RigLogic.h>
#include <tdm/Computations.h>
#include <tdm/Quat.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using Matrix = tdm::fmat4;
using Vector = tdm::fvec4;

static Matrix transform(const float* bind, const float* delta) {
    const auto q = tdm::fquat{bind[3], bind[4], bind[5], bind[6]} *
        (delta ? tdm::fquat{delta[3], delta[4], delta[5], delta[6]} : tdm::fquat{});
    const auto [x, y, z, w] = q;
    const float sx = bind[7] + (delta ? delta[7] : 0.f);
    const float sy = bind[8] + (delta ? delta[8] : 0.f);
    const float sz = bind[9] + (delta ? delta[9] : 0.f);
    Matrix m = Matrix::identity();
    m(0, 0) = (1 - 2 * (y*y + z*z)) * sx;
    m(0, 1) = 2 * (x*y - z*w) * sy;
    m(0, 2) = 2 * (x*z + y*w) * sz;
    m(1, 0) = 2 * (x*y + z*w) * sx;
    m(1, 1) = (1 - 2 * (x*x + z*z)) * sy;
    m(1, 2) = 2 * (y*z - x*w) * sz;
    m(2, 0) = 2 * (x*z - y*w) * sx;
    m(2, 1) = 2 * (y*z + x*w) * sy;
    m(2, 2) = (1 - 2 * (x*x + y*y)) * sz;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        m(axis, 3) = bind[axis] + (delta ? delta[axis] : 0.f);
    }
    return m;
}

static std::vector<Matrix> joint_world(
    const dna::Reader& reader, const float* bind, const float* delta) {
    std::vector<Matrix> world(reader.getJointCount());
    for (std::uint16_t joint = 0; joint < reader.getJointCount(); ++joint) {
        const auto parent = reader.getJointParentIndex(joint);
        const auto local = transform(bind + joint * 10, delta ? delta + joint * 10 : nullptr);
        if (parent == joint || parent >= world.size()) {
            world[joint] = local;
        } else if (parent < joint) {
            world[joint] = world[parent] * local;
        } else {
            throw std::runtime_error("Expected parent-first DNA joint order");
        }
    }
    return world;
}

static void export_pose(
    const dna::Reader& reader, const std::vector<Matrix>& skin, const std::filesystem::path& path) {
    if (std::filesystem::exists(path)) {
        throw std::runtime_error("Refusing to overwrite a reference mesh");
    }
    std::ofstream out(path);
    out.precision(9);
    std::uint32_t offset = 1u;
    const float meters = reader.getTranslationUnit() == dna::TranslationUnit::cm ? 0.01f : 1.0f;
    for (const auto mesh : reader.getMeshIndicesForLOD(0)) {
        const auto name = reader.getMeshName(mesh);
        out << "o " << std::string_view(name.data(), name.size()) << '\n';
        const auto count = reader.getVertexPositionCount(mesh);
        for (std::uint32_t vertex = 0; vertex < count; ++vertex) {
            const auto p = reader.getVertexPosition(mesh, vertex);
            const auto joints = reader.getSkinWeightsJointIndices(mesh, vertex);
            const auto weights = reader.getSkinWeightsValues(mesh, vertex);
            const Vector rest{p.x, p.y, p.z, 1.0f};
            Vector point{};
            float total = 0.f;
            for (std::uint32_t i = 0; i < joints.size(); ++i) {
                point += (skin.at(joints[i]) * rest) * weights[i];
                total += weights[i];
            }
            point = total > 0.f ? point / total : rest;
            out << "v " << point[0] * meters << ' ' << point[1] * meters
                << ' ' << point[2] * meters << '\n';
        }
        const auto lookup = reader.getVertexLayoutPositionIndices(mesh);
        const bool reverse = reader.getFaceWindingOrder() == dna::FaceWindingOrder::cw;
        for (std::uint32_t face = 0; face < reader.getFaceCount(mesh); ++face) {
            const auto layout = reader.getFaceVertexLayoutIndices(mesh, face);
            for (std::size_t i = 2; i < layout.size(); ++i) {
                const auto a = lookup[layout[0]] + offset;
                const auto b = lookup[layout[i - 1]] + offset;
                const auto c = lookup[layout[i]] + offset;
                out << "f " << a << ' ' << (reverse ? c : b) << ' ' << (reverse ? b : c) << '\n';
            }
        }
        offset += count;
    }
    if (!out) {
        throw std::runtime_error("Could not write reference mesh");
    }
}

struct PreviewMesh {
    std::string part;
    std::uint16_t index;
    std::array<std::size_t, 4> offsets;
    std::array<std::size_t, 4> counts;
    std::array<float, 3> minimum;
    std::array<float, 3> maximum;
};

static void append_u32(std::vector<char>& bytes, std::uint32_t value) {
    for (unsigned shift = 0; shift < 32; shift += 8) {
        bytes.push_back(static_cast<char>((value >> shift) & 0xffu));
    }
}

static void append_float(std::vector<char>& bytes, float value) {
    if (!std::isfinite(value)) {
        throw std::runtime_error("Non-finite vertex attribute in DNA");
    }
    append_u32(bytes, std::bit_cast<std::uint32_t>(value));
}

static dna::Configuration preview_coordinate_config() {
    dna::Configuration config{};
    config.coordinateSystemTransformPolicy = dna::CoordinateSystemTransformPolicy::Transform;
    config.coordinateSystem = {dna::Direction::right, dna::Direction::up, dna::Direction::front};
    return config;
}

static void append_preview_part(const char* input, const char* part, std::vector<char>& bin,
                                std::vector<PreviewMesh>& meshes) {
    const auto stream = rl4::makeScoped<rl4::FileStream>(
        input, rl4::FileStream::AccessMode::Read, rl4::FileStream::OpenMode::Binary);
    const auto reader = rl4::makeScoped<rl4::BinaryStreamReader>(stream.get(), preview_coordinate_config());
    reader->read();
    if (!rl4::Status::isOk()) {
        throw std::runtime_error(std::string(input) + ": " + rl4::Status::get().message);
    }
    if (reader->getLODCount() == 0) {
        throw std::runtime_error(std::string(part) + " DNA has no geometry LODs");
    }
    const auto first_mesh = meshes.size();
    const auto meters = reader->getTranslationUnit() == dna::TranslationUnit::cm ? 0.01f : 1.0f;
    const bool reverse = reader->getFaceWindingOrder() == dna::FaceWindingOrder::cw;
    for (const auto mesh : reader->getMeshIndicesForLOD(0)) {
        const auto vertices = reader->getVertexLayoutCount(mesh);
        const auto positions = reader->getVertexPositionCount(mesh);
        const auto normals = reader->getVertexNormalCount(mesh);
        const auto texture_coordinates = reader->getVertexTextureCoordinateCount(mesh);
        if (vertices == 0 || reader->getFaceCount(mesh) == 0) {
            continue;
        }
        PreviewMesh entry{part, mesh, {}, {vertices, vertices, vertices, 0}, {}, {}};
        entry.minimum.fill(std::numeric_limits<float>::infinity());
        entry.maximum.fill(-std::numeric_limits<float>::infinity());
        entry.offsets[0] = bin.size();
        for (std::uint32_t i = 0; i < vertices; ++i) {
            const auto layout = reader->getVertexLayout(mesh, i);
            if (layout.position >= positions || layout.normal >= normals || layout.textureCoordinate >= texture_coordinates) {
                throw std::runtime_error("DNA vertex layout refers to a missing attribute");
            }
            const auto p = reader->getVertexPosition(mesh, layout.position);
            const std::array coordinates{p.x * meters, p.y * meters, p.z * meters};
            for (std::size_t axis = 0; axis < coordinates.size(); ++axis) {
                append_float(bin, coordinates[axis]);
                entry.minimum[axis] = std::min(entry.minimum[axis], coordinates[axis]);
                entry.maximum[axis] = std::max(entry.maximum[axis], coordinates[axis]);
            }
        }
        entry.offsets[1] = bin.size();
        for (std::uint32_t i = 0; i < vertices; ++i) {
            const auto n = reader->getVertexNormal(mesh, reader->getVertexLayout(mesh, i).normal);
            const float length = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
            if (!(length > 0.0f) || !std::isfinite(length)) {
                throw std::runtime_error("Invalid vertex normal in DNA");
            }
            for (const auto value : {n.x, n.y, n.z}) {
                append_float(bin, value / length);
            }
        }
        entry.offsets[2] = bin.size();
        for (std::uint32_t i = 0; i < vertices; ++i) {
            const auto uv = reader->getVertexTextureCoordinate(mesh, reader->getVertexLayout(mesh, i).textureCoordinate);
            append_float(bin, uv.u);
            append_float(bin, 1.0f - uv.v);
        }
        entry.offsets[3] = bin.size();
        for (std::uint32_t face = 0; face < reader->getFaceCount(mesh); ++face) {
            const auto layout = reader->getFaceVertexLayoutIndices(mesh, face);
            for (std::size_t i = 2; i < layout.size(); ++i) {
                const std::array triangle{layout[0], layout[reverse ? i : i - 1], layout[reverse ? i - 1 : i]};
                for (const auto index : triangle) {
                    if (index >= vertices) {
                        throw std::runtime_error("DNA face index is out of bounds");
                    }
                    append_u32(bin, index);
                }
                entry.counts[3] += 3;
            }
        }
        if (entry.counts[3] == 0) {
            bin.resize(entry.offsets[0]);
        } else {
            meshes.push_back(entry);
        }
    }
    if (meshes.size() == first_mesh) {
        throw std::runtime_error(std::string(part) + " DNA has no LOD0 geometry");
    }
}

static void write_preview_glb(const char* head, const char* body, const std::filesystem::path& output) {
    if (output.extension() != ".glb" || std::filesystem::exists(output)) {
        throw std::runtime_error("Provide a new output path ending in .glb");
    }
    std::vector<PreviewMesh> meshes;
    std::vector<char> bin;
    append_preview_part(head, "Head", bin, meshes);
    append_preview_part(body, "Body", bin, meshes);

    std::ostringstream json;
    json.imbue(std::locale::classic());
    json.precision(std::numeric_limits<float>::max_digits10);
    json << R"({"asset":{"version":"2.0","generator":"Foreplay MetaHuman geometry preview"},"scene":0,"scenes":[{"nodes":[)";
    for (std::size_t i = 0; i < meshes.size(); ++i) {
        json << (i ? "," : "") << i;
    }
    json << R"(]}],"nodes":[)";
    for (std::size_t i = 0; i < meshes.size(); ++i) {
        json << (i ? "," : "") << R"({"mesh":)" << i << '}';
    }
    json << R"(],"meshes":[)";
    for (std::size_t i = 0; i < meshes.size(); ++i) {
        const auto &mesh = meshes[i];
        json << (i ? "," : "") << R"({"name":")" << mesh.part << " " << mesh.index
             << R"(","primitives":[{"attributes":{"POSITION":)" << i * 4
             << R"(,"NORMAL":)" << i * 4 + 1 << R"(,"TEXCOORD_0":)" << i * 4 + 2
             << R"(},"indices":)" << i * 4 + 3 << "}]}";
    }
    json << R"(],"accessors":[)";
    for (std::size_t i = 0; i < meshes.size(); ++i) {
        for (std::size_t a = 0; a < 4; ++a) {
            const auto &mesh = meshes[i];
            json << ((i || a) ? "," : "") << R"({"bufferView":)" << i * 4 + a
                 << R"(,"componentType":)" << (a == 3 ? 5125 : 5126)
                 << R"(,"count":)" << mesh.counts[a] << R"(,"type":")"
                 << (a == 3 ? "SCALAR" : a == 2 ? "VEC2" : "VEC3") << '"';
            if (a == 0) {
                json << R"(,"min":[)" << mesh.minimum[0] << ',' << mesh.minimum[1] << ',' << mesh.minimum[2]
                     << R"(],"max":[)" << mesh.maximum[0] << ',' << mesh.maximum[1] << ',' << mesh.maximum[2] << ']';
            }
            json << '}';
        }
    }
    json << R"(],"bufferViews":[)";
    constexpr std::array element_sizes{12u, 12u, 8u, 4u};
    for (std::size_t i = 0; i < meshes.size(); ++i) {
        for (std::size_t a = 0; a < 4; ++a) {
            json << ((i || a) ? "," : "") << R"({"buffer":0,"byteOffset":)" << meshes[i].offsets[a]
                 << R"(,"byteLength":)" << meshes[i].counts[a] * element_sizes[a] << '}';
        }
    }
    json << R"(],"buffers":[{"byteLength":)" << bin.size() << "}]}";
    auto manifest = json.str();
    manifest.append((4 - manifest.size() % 4) % 4, ' ');
    const auto size = 28 + manifest.size() + bin.size();
    if (size > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("Geometry exceeds the GLB size limit");
    }
    std::ofstream out(output, std::ios::binary);
    std::vector<char> header{'g', 'l', 'T', 'F'};
    append_u32(header, 2);
    append_u32(header, static_cast<std::uint32_t>(size));
    append_u32(header, static_cast<std::uint32_t>(manifest.size()));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write("JSON", 4);
    out.write(manifest.data(), static_cast<std::streamsize>(manifest.size()));
    header.clear();
    append_u32(header, static_cast<std::uint32_t>(bin.size()));
    out.write(header.data(), 4);
    out.write("BIN\0", 4);
    out.write(bin.data(), static_cast<std::streamsize>(bin.size()));
    out.close();
    if (!out) {
        throw std::runtime_error("Could not write MetaHuman GLB preview");
    }
    std::cout << "Wrote " << meshes.size() << " neutral LOD0 meshes in meters\n";
}

int main(int argc, char** argv) {
    if (argc == 5 && std::string_view(argv[1]) == "--neutral-glb") {
        try {
            write_preview_glb(argv[2], argv[3], argv[4]);
            return 0;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    if (argc != 3) {
        std::cerr << "usage: persona_riglogic_mesh <head.dna> <new-output-directory>\n"
                     "       persona_riglogic_mesh --neutral-glb <head.dna> <body.dna> <new-preview.glb>\n";
        return 2;
    }
    try {
        const std::filesystem::path output(argv[2]);
        if (!std::filesystem::create_directory(output)) {
            throw std::runtime_error("The output directory must be new");
        }
        const auto stream = rl4::makeScoped<rl4::FileStream>(
            argv[1], rl4::FileStream::AccessMode::Read, rl4::FileStream::OpenMode::Binary);
        const auto reader = rl4::makeScoped<rl4::BinaryStreamReader>(stream.get(), preview_coordinate_config());
        reader->read();
        if (!rl4::Status::isOk()) {
            throw std::runtime_error(rl4::Status::get().message);
        }
        if (reader->getBlendShapeChannelCount() != 0) {
            throw std::runtime_error("This fixture exporter supports joint-only face DNA");
        }
        rl4::Configuration config{};
        config.rotationType = rl4::RotationType::Quaternions;
        const auto rig = rl4::makeScoped<rl4::RigLogic>(reader.get(), config);
        const auto instance = rl4::makeScoped<rl4::RigInstance>(rig.get());
        const auto bind = rig->getNeutralJointValues();
        const auto bind_world = joint_world(*reader, bind.data(), nullptr);
        const std::array names{"neutral", "blink", "smile", "jaw-open"};
        for (std::size_t pose = 0; pose < names.size(); ++pose) {
            for (std::uint16_t i = 0; i < reader->getRawControlCount(); ++i) {
                const auto raw = reader->getRawControlName(i);
                const std::string_view name(raw.data(), raw.size());
                float weight = 0.f;
                if (pose == 1 && (name.ends_with(".eyeBlinkL") || name.ends_with(".eyeBlinkR"))) {
                    weight = 1.0f;
                } else if (pose == 2 && name.ends_with(".mouthCornerPullL")) {
                    weight = 0.82f;
                } else if (pose == 2 && name.ends_with(".mouthCornerPullR")) {
                    weight = 0.76f;
                } else if (pose >= 2 && name.ends_with(".jawOpen")) {
                    weight = pose == 2 ? 0.16f : 0.77f;
                }
                instance->setRawControl(i, weight);
            }
            rig->calculate(instance.get());
            auto skin = joint_world(*reader, bind.data(), instance->getJointOutputs().data());
            for (std::size_t i = 0; i < skin.size(); ++i) {
                skin[i] = skin[i] * tdm::inverse(bind_world[i]);
            }
            export_pose(*reader, skin, output / (std::string(names[pose]) + ".obj"));
            std::cout << names[pose] << " LOD0 posed mesh\n";
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
