// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Offline OpenRigLogic oracle for the DNA 2.8 skinned-pose bridge.
// Replicates scripts/persona_riglogic_mesh.cpp exactly (Quaternions rotation
// config, preview coordinate-system conversion, the same four raw-control
// poses) and prints full-precision float hashes of the skinned LOD0
// positions. Build:
//
//   c++ -std=c++20 -O2 -I "$OPENRIGLOGIC_SRC/include" \
//     scripts/persona_dna_v28_skin_probe.cpp \
//     "$OPENRIGLOGIC_BUILD/libriglogic413_5_2.a" -o /tmp/persona_dna_v28_skin_probe
//
// Usage: persona_dna_v28_skin_probe <head.dna> [raw]
// Pass "raw" to skip the exporter's coordinate-system conversion (for parity isolation).

#include <riglogic/RigLogic.h>
#include <tdm/Computations.h>
#include <tdm/Quat.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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
    m(0, 0) = (1 - 2 * (y * y + z * z)) * sx;
    m(0, 1) = 2 * (x * y - z * w) * sy;
    m(0, 2) = 2 * (x * z + y * w) * sz;
    m(1, 0) = 2 * (x * y + z * w) * sx;
    m(1, 1) = (1 - 2 * (x * x + z * z)) * sy;
    m(1, 2) = 2 * (y * z - x * w) * sz;
    m(2, 0) = 2 * (x * z - y * w) * sx;
    m(2, 1) = 2 * (y * z + x * w) * sy;
    m(2, 2) = (1 - 2 * (x * x + y * y)) * sz;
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
            std::fprintf(stderr, "Expected parent-first DNA joint order\n");
            std::exit(1);
        }
    }
    return world;
}

static dna::Configuration preview_coordinate_config() {
    dna::Configuration config{};
    config.coordinateSystemTransformPolicy = dna::CoordinateSystemTransformPolicy::Transform;
    config.coordinateSystem = {dna::Direction::right, dna::Direction::up, dna::Direction::front};
    return config;
}

static std::uint64_t fnv1a64(const std::vector<float>& values) {
    std::uint64_t hash = 14695981039346656037ull;
    for (const float value : values) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        for (int b = 0; b < 4; ++b) {
            hash ^= static_cast<std::uint64_t>((bits >> (b * 8)) & 0xFFu);
            hash *= 1099511628211ull;
        }
    }
    return hash;
}

int main(int argc, char** argv) {
    if (argc < 2 || argc > 4) {
        std::fprintf(stderr, "usage: %s head.dna [raw] [dump_prefix]\n", argv[0]);
        return 2;
    }
    const bool rawBasis = (argc >= 3) && (std::string_view(argv[2]) == "raw");
    const char* dumpPrefix = (argc == 4) ? argv[3] : nullptr;
    auto stream = rl4::makeScoped<rl4::FileStream>(
        argv[1], rl4::FileStream::AccessMode::Read, rl4::FileStream::OpenMode::Binary);
    auto reader = rawBasis
        ? rl4::makeScoped<rl4::BinaryStreamReader>(stream.get())
        : rl4::makeScoped<rl4::BinaryStreamReader>(stream.get(), preview_coordinate_config());
    reader->read();
    if (!rl4::Status::isOk()) {
        std::fprintf(stderr, "DNA read failed: %s\n", rl4::Status::get().message);
        return 1;
    }
    rl4::Configuration config{};
    config.rotationType = rl4::RotationType::Quaternions;
    auto rig = rl4::makeScoped<rl4::RigLogic>(reader.get(), config);
    auto instance = rl4::makeScoped<rl4::RigInstance>(rig.get());
    const auto bind = rig->getNeutralJointValues();
    const auto bindWorld = joint_world(*reader, bind.data(), nullptr);
    const float meters = reader->getTranslationUnit() == dna::TranslationUnit::cm ? 0.01f : 1.0f;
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
            skin[i] = skin[i] * tdm::inverse(bindWorld[i]);
        }

        std::vector<float> positions;
        for (const auto mesh : reader->getMeshIndicesForLOD(0)) {
            const auto count = reader->getVertexPositionCount(mesh);
            for (std::uint32_t vertex = 0; vertex < count; ++vertex) {
                const auto p = reader->getVertexPosition(mesh, vertex);
                const auto joints = reader->getSkinWeightsJointIndices(mesh, vertex);
                const auto weights = reader->getSkinWeightsValues(mesh, vertex);
                const Vector rest{p.x, p.y, p.z, 1.0f};
                Vector point{};
                float total = 0.f;
                for (std::uint32_t i = 0; i < joints.size(); ++i) {
                    point += (skin.at(joints[i]) * rest) * weights[i];
                    total += weights[i];
                }
                point = total > 0.f ? point / total : rest;
                positions.push_back(point[0] * meters);
                positions.push_back(point[1] * meters);
                positions.push_back(point[2] * meters);
            }
        }
        std::printf("pose=%s\n", names[pose]);
        std::printf("skinned.positions=%zu\n", positions.size() / 3);
        std::printf("skinned.preview_positions_fnv1a64=0x%016llx\n",
                    static_cast<unsigned long long>(fnv1a64(positions)));
        if (dumpPrefix != nullptr) {
            const std::string path = std::string(dumpPrefix) + "_" + names[pose] + ".bin";
            FILE* dump = std::fopen(path.c_str(), "wb");
            if (dump == nullptr) {
                std::fprintf(stderr, "cannot write %s\n", path.c_str());
                return 1;
            }
            std::fwrite(positions.data(), sizeof(float), positions.size(), dump);
            std::fclose(dump);
        }
    }
    return 0;
}
