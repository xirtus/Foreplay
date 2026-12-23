// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Offline OpenRigLogic oracle for the clean-room DNA 2.8 evaluator.
// Build (from the repo root, with the upstream checkout used by the persona
// extraction notes):
//
//   c++ -std=c++17 -O2 -I "$OPENRIGLOGIC_SRC/include" \
//     scripts/persona_dna_v28_eval_probe.cpp \
//     "$OPENRIGLOGIC_BUILD/libriglogic413_5_2.a" -o /tmp/persona_dna_v28_eval_probe
//
// Usage:
//   persona_dna_v28_eval_probe file.dna --lod 0 --pose jawOpen --stage psd
//   persona_dna_v28_eval_probe file.dna --geometry-summary
//
// Poses: initial | zero | jawOpen | eyeBlinkL | mouthCornerPullL |
//        deterministic | deterministic2 | deterministic_wide |
//        export-neutral | export-blink | export-smile | export-jaw-open
// Stages: psd | rbf-psd | all
//
// The probe uses Scalar/Float/Precise evaluation so it is deterministic and
// comparable to the scalar clean-room evaluator. The "psd" stage deliberately
// calls only calculateMLControls + calculateRBFControls + calculatePSDControls
// when --with-rbf is passed, or only calculatePSDControls by default (matching
// a freshly reset instance whose RBF controls are still zero).

#include <riglogic/RigLogic.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::string_view view(const rl4::StringView& value) {
    return value.size() == 0 ? std::string_view()
                             : std::string_view(value.data(), value.size());
}

std::uint64_t fnv1a64(const float* values, std::size_t count) {
    std::uint64_t hash = 14695981039346656037ull;
    for (std::size_t i = 0; i < count; ++i) {
        std::uint32_t bits = 0;
        static_assert(sizeof(bits) == sizeof(values[i]), "float bit copy");
        std::memcpy(&bits, &values[i], sizeof(bits));
        for (int b = 0; b < 4; ++b) {
            hash ^= static_cast<std::uint64_t>((bits >> (b * 8)) & 0xFFu);
            hash *= 1099511628211ull;
        }
    }
    return hash;
}

std::size_t countNonZero(const float* values, std::size_t count, float threshold) {
    std::size_t nonzero = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (std::fabs(values[i]) > threshold) {
            ++nonzero;
        }
    }
    return nonzero;
}

struct GeometryHash {
    std::uint64_t value = 14695981039346656037ull;

    void byte(std::uint8_t input) {
        value ^= static_cast<std::uint64_t>(input);
        value *= 1099511628211ull;
    }
    void u16(std::uint16_t input) {
        byte(static_cast<std::uint8_t>(input & 0xFFu));
        byte(static_cast<std::uint8_t>((input >> 8) & 0xFFu));
    }
    void u32(std::uint32_t input) {
        for (int b = 0; b < 4; ++b) {
            byte(static_cast<std::uint8_t>((input >> (b * 8)) & 0xFFu));
        }
    }
    void f32(float input) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &input, sizeof(bits));
        u32(bits);
    }
};

void printGeometrySummary(const dna::Reader* reader) {
    GeometryHash positionsHash;
    GeometryHash uvsHash;
    GeometryHash normalsHash;
    GeometryHash layoutsHash;
    GeometryHash facesHash;
    GeometryHash skinWeightsHash;
    GeometryHash blendShapeHash;
    std::uint64_t positionCount = 0;
    std::uint64_t uvCount = 0;
    std::uint64_t normalCount = 0;
    std::uint64_t layoutCount = 0;
    std::uint64_t faceCount = 0;
    std::uint64_t faceIndexCount = 0;
    std::uint64_t maxInfluenceSum = 0;
    std::uint64_t skinWeightCount = 0;
    std::uint64_t skinWeightValueCount = 0;
    std::uint64_t skinWeightJointIndexCount = 0;
    std::uint64_t blendShapeTargetCount = 0;
    std::uint64_t blendShapeDeltaCount = 0;
    std::uint64_t blendShapeVertexIndexCount = 0;
    const auto meshCount = reader->getMeshCount();
    for (std::uint16_t mesh = 0; mesh < meshCount; ++mesh) {
        const auto pCount = reader->getVertexPositionCount(mesh);
        positionCount += pCount;
        for (std::uint32_t i = 0; i < pCount; ++i) {
            const auto value = reader->getVertexPosition(mesh, i);
            positionsHash.f32(value.x);
            positionsHash.f32(value.y);
            positionsHash.f32(value.z);
        }
        const auto tCount = reader->getVertexTextureCoordinateCount(mesh);
        uvCount += tCount;
        for (std::uint32_t i = 0; i < tCount; ++i) {
            const auto value = reader->getVertexTextureCoordinate(mesh, i);
            uvsHash.f32(value.u);
            uvsHash.f32(value.v);
        }
        const auto nCount = reader->getVertexNormalCount(mesh);
        normalCount += nCount;
        for (std::uint32_t i = 0; i < nCount; ++i) {
            const auto value = reader->getVertexNormal(mesh, i);
            normalsHash.f32(value.x);
            normalsHash.f32(value.y);
            normalsHash.f32(value.z);
        }
        const auto lCount = reader->getVertexLayoutCount(mesh);
        layoutCount += lCount;
        for (std::uint32_t i = 0; i < lCount; ++i) {
            const auto value = reader->getVertexLayout(mesh, i);
            layoutsHash.u32(value.position);
            layoutsHash.u32(value.textureCoordinate);
            layoutsHash.u32(value.normal);
        }
        const auto fCount = reader->getFaceCount(mesh);
        faceCount += fCount;
        for (std::uint32_t i = 0; i < fCount; ++i) {
            const auto indices = reader->getFaceVertexLayoutIndices(mesh, i);
            facesHash.u32(static_cast<std::uint32_t>(indices.size()));
            faceIndexCount += indices.size();
            for (const auto index : indices) {
                facesHash.u32(index);
            }
        }
        maxInfluenceSum += reader->getMaximumInfluencePerVertex(mesh);
        const auto wCount = reader->getSkinWeightsCount(mesh);
        skinWeightCount += wCount;
        for (std::uint32_t i = 0; i < wCount; ++i) {
            const auto weights = reader->getSkinWeightsValues(mesh, i);
            const auto joints = reader->getSkinWeightsJointIndices(mesh, i);
            skinWeightsHash.u32(static_cast<std::uint32_t>(weights.size()));
            skinWeightValueCount += weights.size();
            for (const auto weight : weights) {
                skinWeightsHash.f32(weight);
            }
            skinWeightsHash.u32(static_cast<std::uint32_t>(joints.size()));
            skinWeightJointIndexCount += joints.size();
            for (const auto joint : joints) {
                skinWeightsHash.u16(joint);
            }
        }
        const auto bCount = reader->getBlendShapeTargetCount(mesh);
        blendShapeTargetCount += bCount;
        for (std::uint16_t i = 0; i < bCount; ++i) {
            const auto deltaCount = reader->getBlendShapeTargetDeltaCount(mesh, i);
            blendShapeHash.u16(reader->getBlendShapeChannelIndex(mesh, i));
            blendShapeHash.u32(deltaCount);
            blendShapeDeltaCount += deltaCount;
            for (std::uint32_t d = 0; d < deltaCount; ++d) {
                const auto value = reader->getBlendShapeTargetDelta(mesh, i, d);
                blendShapeHash.f32(value.x);
                blendShapeHash.f32(value.y);
                blendShapeHash.f32(value.z);
            }
            const auto indices = reader->getBlendShapeTargetVertexIndices(mesh, i);
            blendShapeHash.u32(static_cast<std::uint32_t>(indices.size()));
            blendShapeVertexIndexCount += indices.size();
            for (const auto index : indices) {
                blendShapeHash.u32(index);
            }
        }
    }
    std::printf("geometry.mesh_count=%u\n", static_cast<unsigned>(meshCount));
    std::printf("geometry.positions.count=%llu\n", static_cast<unsigned long long>(positionCount));
    std::printf("geometry.positions.fnv1a64=0x%016llx\n", static_cast<unsigned long long>(positionsHash.value));
    std::printf("geometry.texture_coordinates.count=%llu\n", static_cast<unsigned long long>(uvCount));
    std::printf("geometry.texture_coordinates.fnv1a64=0x%016llx\n", static_cast<unsigned long long>(uvsHash.value));
    std::printf("geometry.normals.count=%llu\n", static_cast<unsigned long long>(normalCount));
    std::printf("geometry.normals.fnv1a64=0x%016llx\n", static_cast<unsigned long long>(normalsHash.value));
    std::printf("geometry.vertex_layouts.count=%llu\n", static_cast<unsigned long long>(layoutCount));
    std::printf("geometry.vertex_layouts.fnv1a64=0x%016llx\n", static_cast<unsigned long long>(layoutsHash.value));
    std::printf("geometry.faces.count=%llu\n", static_cast<unsigned long long>(faceCount));
    std::printf("geometry.face_indices.count=%llu\n", static_cast<unsigned long long>(faceIndexCount));
    std::printf("geometry.faces.fnv1a64=0x%016llx\n", static_cast<unsigned long long>(facesHash.value));
    std::printf("geometry.maximum_influence_per_vertex_sum=%llu\n", static_cast<unsigned long long>(maxInfluenceSum));
    std::printf("geometry.skin_weights.count=%llu\n", static_cast<unsigned long long>(skinWeightCount));
    std::printf("geometry.skin_weight_values.count=%llu\n", static_cast<unsigned long long>(skinWeightValueCount));
    std::printf("geometry.skin_weight_joint_indices.count=%llu\n", static_cast<unsigned long long>(skinWeightJointIndexCount));
    std::printf("geometry.skin_weights.fnv1a64=0x%016llx\n", static_cast<unsigned long long>(skinWeightsHash.value));
    std::printf("geometry.blend_shape_targets.count=%llu\n", static_cast<unsigned long long>(blendShapeTargetCount));
    std::printf("geometry.blend_shape_deltas.count=%llu\n", static_cast<unsigned long long>(blendShapeDeltaCount));
    std::printf("geometry.blend_shape_vertex_indices.count=%llu\n", static_cast<unsigned long long>(blendShapeVertexIndexCount));
    std::printf("geometry.blend_shape_targets.fnv1a64=0x%016llx\n", static_cast<unsigned long long>(blendShapeHash.value));
}

int findRaw(const dna::Reader* reader, const char* name) {
    for (std::uint16_t i = 0; i < reader->getRawControlCount(); ++i) {
        if (view(reader->getRawControlName(i)) == name) {
            return i;
        }
    }
    return -1;
}

void setPose(rl4::RigInstance* instance, const dna::Reader* reader, const std::string& pose) {
    auto raw = instance->getRawControlValues();
    const auto count = static_cast<std::size_t>(reader->getRawControlCount());
    auto setAll = [&](auto makeValue) {
        for (std::size_t i = 0; i < count; ++i) {
            raw[i] = makeValue(i);
        }
    };
    if (pose == "initial") {
        return;
    }
    if (pose == "zero") {
        setAll([](std::size_t) { return 0.0f; });
        return;
    }
    if (pose == "deterministic") {
        setAll([](std::size_t i) {
            const auto x = (static_cast<std::uint64_t>(i) * 2654435761ull >> 16) & 0xFFFFull;
            return static_cast<float>(x) / 65535.0f;
        });
        return;
    }
    if (pose == "deterministic2") {
        setAll([](std::size_t i) { return static_cast<float>((i * 37) % 101) / 100.0f; });
        return;
    }
    if (pose == "deterministic_wide") {
        setAll([](std::size_t i) {
            const auto x = (static_cast<std::uint64_t>(i) * 2654435761ull >> 16) & 0xFFFFull;
            return (static_cast<float>(x) - 32768.0f) / 16384.0f;
        });
        return;
    }
    auto endsWith = [](std::string_view value, std::string_view suffix) {
        return value.size() >= suffix.size()
            && value.substr(value.size() - suffix.size()) == suffix;
    };
    if (pose == "export-neutral") {
        setAll([](std::size_t) { return 0.0f; });
        return;
    }
    if (pose == "export-blink" || pose == "export-smile" || pose == "export-jaw-open") {
        setAll([&](std::size_t i) {
            const auto rawName = reader->getRawControlName(static_cast<std::uint16_t>(i));
            const std::string_view name(rawName.data(), rawName.size());
            if (pose == "export-blink"
                && (endsWith(name, ".eyeBlinkL") || endsWith(name, ".eyeBlinkR"))) {
                return 1.0f;
            }
            if (pose == "export-smile") {
                if (endsWith(name, ".mouthCornerPullL")) { return 0.82f; }
                if (endsWith(name, ".mouthCornerPullR")) { return 0.76f; }
                if (endsWith(name, ".jawOpen")) { return 0.16f; }
            }
            if (pose == "export-jaw-open" && endsWith(name, ".jawOpen")) { return 0.77f; }
            return 0.0f;
        });
        return;
    }
    const char* rawName = nullptr;
    if (pose == "jawOpen") {
        rawName = "CTRL_expressions.jawOpen";
    } else if (pose == "eyeBlinkL") {
        rawName = "CTRL_expressions.eyeBlinkL";
    } else if (pose == "mouthCornerPullL") {
        rawName = "CTRL_expressions.mouthCornerPullL";
    }
    if (rawName == nullptr) {
        // Also accept any exact raw control name as a pose (sets it to 1.0).
        const int direct = findRaw(reader, pose.c_str());
        if (direct >= 0) {
            raw[direct] = 1.0f;
            return;
        }
        std::fprintf(stderr, "unknown pose/raw control: %s\n", pose.c_str());
        std::exit(2);
    }
    const int index = findRaw(reader, rawName);
    if (index < 0) {
        std::fprintf(stderr, "raw control not found: %s\n", rawName);
        std::exit(2);
    }
    raw[index] = 1.0f;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s file.dna --lod N --pose NAME [--stage psd|rbf-psd|all] [--with-rbf]\n",
                     argv[0]);
        return 2;
    }
    std::string pose = "initial";
    std::string stage = "psd";
    std::uint16_t lod = 0;
    bool withRbf = false;
    bool geometrySummary = false;
    bool loadTwistSwing = true;
    std::string dumpPsdFile;
    std::string dumpRbfFile;
    std::string dumpJointFile;
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--lod" && i + 1 < argc) {
            lod = static_cast<std::uint16_t>(std::stoul(argv[++i]));
        } else if (arg == "--pose" && i + 1 < argc) {
            pose = argv[++i];
        } else if (arg == "--stage" && i + 1 < argc) {
            stage = argv[++i];
        } else if (arg == "--with-rbf") {
            withRbf = true;
        } else if (arg == "--geometry-summary") {
            geometrySummary = true;
        } else if (arg == "--no-twist-swing") {
            loadTwistSwing = false;
        } else if (arg == "--dump-psd-file" && i + 1 < argc) {
            dumpPsdFile = argv[++i];
        } else if (arg == "--dump-rbf-file" && i + 1 < argc) {
            dumpRbfFile = argv[++i];
        } else if (arg == "--dump-joint-file" && i + 1 < argc) {
            dumpJointFile = argv[++i];
        }
    }

    auto stream = rl4::makeScoped<rl4::FileStream>(
        argv[1], rl4::FileStream::AccessMode::Read, rl4::FileStream::OpenMode::Binary);
    auto reader = rl4::makeScoped<rl4::BinaryStreamReader>(stream.get());
    reader->read();
    auto* dna = reader.get();

    if (geometrySummary) {
        printGeometrySummary(dna);
        return 0;
    }

    rl4::Configuration config;
    config.calculationType = rl4::CalculationType::Scalar;
    config.floatingPointType = rl4::FloatingPointType::Float;
    config.floatingPointModel = rl4::FloatingPointModel::Precise;
    config.loadTwistSwingBehavior = loadTwistSwing;

    auto* rig = rl4::RigLogic::create(dna, config);
    if (rig == nullptr) {
        std::fprintf(stderr, "RigLogic::create failed\n");
        return 1;
    }
    auto* instance = rl4::RigInstance::create(rig);
    instance->setLOD(lod);
    setPose(instance, dna, pose);

    if (stage == "psd") {
        if (withRbf) {
            rig->calculateMLControls(instance);
            rig->calculateRBFControls(instance);
        }
        rig->calculatePSDControls(instance);
    } else if (stage == "rbf-psd") {
        rig->calculateMLControls(instance);
        rig->calculateRBFControls(instance);
        rig->calculatePSDControls(instance);
    } else if (stage == "all") {
        rig->calculate(instance);
    } else {
        std::fprintf(stderr, "unknown stage: %s\n", stage.c_str());
        return 2;
    }

    const auto psd = instance->getPSDControlValues();
    const auto joints = instance->getJointOutputs();
    const auto animated = instance->getAnimatedMapOutputs();

    std::printf("lod=%u\npose=%s\nstage=%s\n", static_cast<unsigned>(lod), pose.c_str(), stage.c_str());
    std::printf("raw_control_count=%u\npsd_control_count=%u\nml_control_count=%u\nrbf_control_count=%u\n",
                static_cast<unsigned>(instance->getRawControlCount()),
                static_cast<unsigned>(instance->getPSDControlCount()),
                static_cast<unsigned>(instance->getMLControlCount()),
                static_cast<unsigned>(instance->getRBFControlCount()));
    if (!dumpPsdFile.empty()) {
        FILE* dump = std::fopen(dumpPsdFile.c_str(), "wb");
        if (dump == nullptr) { std::fprintf(stderr, "cannot write %s\n", dumpPsdFile.c_str()); return 1; }
        std::fwrite(psd.data(), sizeof(float), psd.size(), dump);
        std::fclose(dump);
    }
    std::printf("psd_nonzero=%zu\npsd_fnv1a64=0x%016llx\n",
                countNonZero(psd.data(), psd.size(), 1.0e-6f),
                static_cast<unsigned long long>(fnv1a64(psd.data(), psd.size())));
    std::printf("psd_first8=");
    for (std::size_t i = 0; i < psd.size() && i < 8; ++i) {
        std::printf("%s%.9g", i == 0 ? "" : ",", static_cast<double>(psd[i]));
    }
    std::printf("\n");
    if (!dumpJointFile.empty()) {
        FILE* dump = std::fopen(dumpJointFile.c_str(), "wb");
        if (dump == nullptr) { std::fprintf(stderr, "cannot write %s\n", dumpJointFile.c_str()); return 1; }
        std::fwrite(joints.data(), sizeof(float), joints.size(), dump);
        std::fclose(dump);
    }
    std::printf("joint_output_count=%zu\njoint_nonzero=%zu\njoint_fnv1a64=0x%016llx\n",
                joints.size(), countNonZero(joints.data(), joints.size(), 1.0e-6f),
                static_cast<unsigned long long>(fnv1a64(joints.data(), joints.size())));
    std::printf("animated_output_count=%zu\nanimated_nonzero=%zu\nanimated_fnv1a64=0x%016llx\n",
                animated.size(), countNonZero(animated.data(), animated.size(), 1.0e-6f),
                static_cast<unsigned long long>(fnv1a64(animated.data(), animated.size())));
    if (const auto rbf = instance->getRBFControlValues(); rbf.size() != 0) {
        if (!dumpRbfFile.empty()) {
            FILE* dump = std::fopen(dumpRbfFile.c_str(), "wb");
            if (dump == nullptr) { std::fprintf(stderr, "cannot write %s\n", dumpRbfFile.c_str()); return 1; }
            std::fwrite(rbf.data(), sizeof(float), rbf.size(), dump);
            std::fclose(dump);
        }
        std::printf("rbf_first8=");
        for (std::size_t i = 0; i < rbf.size() && i < 8; ++i) {
            std::printf("%s%.9g", i == 0 ? "" : ",", static_cast<double>(rbf[i]));
        }
        std::printf("\n");
        std::printf("rbf_nonzero=%zu\nrbf_fnv1a64=0x%016llx\n",
                    countNonZero(rbf.data(), rbf.size(), 1.0e-6f),
                    static_cast<unsigned long long>(fnv1a64(rbf.data(), rbf.size())));
    }
    return 0;
}
