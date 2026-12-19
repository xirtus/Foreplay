// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
// Offline clay-render fixture exporter for OpenRigLogic 13.5.2.
// Copyright for input assets remains with their licensors.

#include <riglogic/RigLogic.h>
#include <tdm/Computations.h>
#include <tdm/Quat.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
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

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: persona_riglogic_mesh <head.dna> <new-output-directory>\n";
        return 2;
    }
    try {
        const std::filesystem::path output(argv[2]);
        if (!std::filesystem::create_directory(output)) {
            throw std::runtime_error("The output directory must be new");
        }
        const auto stream = rl4::makeScoped<rl4::FileStream>(
            argv[1], rl4::FileStream::AccessMode::Read, rl4::FileStream::OpenMode::Binary);
        dna::Configuration dna_config{};
        dna_config.coordinateSystemTransformPolicy = dna::CoordinateSystemTransformPolicy::Transform;
        dna_config.coordinateSystem = {dna::Direction::right, dna::Direction::up, dna::Direction::front};
        const auto reader = rl4::makeScoped<rl4::BinaryStreamReader>(stream.get(), dna_config);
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
