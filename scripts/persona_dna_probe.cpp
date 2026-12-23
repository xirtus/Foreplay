// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Offline inspection driver for Epic's MIT-licensed OpenRigLogic.
// Usage: persona_dna_probe file.dna [--names]
//
// The probe is deliberately read-only. It reports what the reference reader
// sees in an indexed DNA stream, so Persona's clean-room importer can be
// checked against the upstream decoder rather than against naming heuristics.

#include <riglogic/RigLogic.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <string_view>

namespace {

std::string_view view(const rl4::StringView& value) {
    return value.size() == 0 ? std::string_view() : std::string_view(value.data(), value.size());
}

const char* axis_name(tdm::axis_dir axis) {
    switch (axis) {
        case tdm::axis_dir::left: return "left";
        case tdm::axis_dir::right: return "right";
        case tdm::axis_dir::up: return "up";
        case tdm::axis_dir::down: return "down";
        case tdm::axis_dir::front: return "front";
        case tdm::axis_dir::back: return "back";
    }
    return "unknown";
}

void print_list(const char* name, const std::vector<std::string_view>& values) {
    std::cout << name << "_count=" << values.size() << '\n';
    for (std::size_t i = 0; i < values.size(); ++i) {
        std::cout << name << '[' << i << "]=" << values[i] << '\n';
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: persona_dna_probe file.dna [--names]\n";
        return 2;
    }
    bool names = false;
    for (int i = 2; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--names") {
            names = true;
        }
    }

    const auto stream = rl4::makeScoped<rl4::FileStream>(
        argv[1], rl4::FileStream::AccessMode::Read, rl4::FileStream::OpenMode::Binary);
    if (!stream) {
        std::cerr << "cannot open " << argv[1] << '\n';
        return 1;
    }
    const auto reader = rl4::makeScoped<rl4::BinaryStreamReader>(stream.get());
    reader->read();
    if (!rl4::Status::isOk()) {
        std::cerr << rl4::Status::get().message << '\n';
        return 1;
    }

    const auto descriptor = reader.get();
    std::cout << "file_format=" << descriptor->getFileFormatGeneration() << '.'
              << descriptor->getFileFormatVersion() << '\n';
    std::cout << "name=" << view(descriptor->getName()) << '\n';
    std::cout << "archetype=" << static_cast<int>(descriptor->getArchetype()) << '\n';
    std::cout << "gender=" << static_cast<int>(descriptor->getGender()) << '\n';
    std::cout << "age=" << descriptor->getAge() << '\n';
    std::cout << "translation_unit=" << static_cast<int>(descriptor->getTranslationUnit()) << '\n';
    std::cout << "rotation_unit=" << static_cast<int>(descriptor->getRotationUnit()) << '\n';
    const auto coord = descriptor->getCoordinateSystem();
    std::cout << "coordinate_system=" << axis_name(coord.x) << "," << axis_name(coord.y) << ","
              << axis_name(coord.z) << '\n';
    std::cout << "rotation_sequence=" << static_cast<int>(descriptor->getRotationSequence()) << '\n';
    const auto sign = descriptor->getRotationSign();
    std::cout << "rotation_sign=" << static_cast<int>(sign.x) << "," << static_cast<int>(sign.y)
              << "," << static_cast<int>(sign.z) << '\n';
    std::cout << "face_winding_order=" << static_cast<int>(descriptor->getFaceWindingOrder()) << '\n';
    std::cout << "metadata_count=" << descriptor->getMetaDataCount() << '\n';
    for (std::uint32_t i = 0; i < descriptor->getMetaDataCount(); ++i) {
        const std::string_view key = view(descriptor->getMetaDataKey(i));
        const std::string keyZ(key);
        std::cout << "metadata[" << i << "].key=" << key << '\n';
        std::cout << "metadata[" << i << "].value="
                  << view(descriptor->getMetaDataValue(keyZ.c_str())) << '\n';
    }

    const std::uint16_t lodCount = descriptor->getLODCount();
    std::cout << "lods=" << lodCount << '\n';
    std::cout << "db_max_lod=" << descriptor->getDBMaxLOD() << '\n';
    std::cout << "db_complexity=" << view(descriptor->getDBComplexity()) << '\n';
    std::cout << "db_name=" << view(descriptor->getDBName()) << '\n';
    std::cout << "gui_controls=" << descriptor->getGUIControlCount() << '\n';
    std::cout << "raw_controls=" << descriptor->getRawControlCount() << '\n';
    std::cout << "joints=" << descriptor->getJointCount() << '\n';
    std::cout << "blendshapes=" << descriptor->getBlendShapeChannelCount() << '\n';
    std::cout << "animated_maps=" << descriptor->getAnimatedMapCount() << '\n';
    std::cout << "meshes=" << descriptor->getMeshCount() << '\n';

    for (std::uint16_t lod = 0; lod < lodCount; ++lod) {
        std::cout << "lod[" << lod << "].joints=" << descriptor->getJointIndicesForLOD(lod).size()
                  << " meshes=" << descriptor->getMeshIndicesForLOD(lod).size()
                  << " blendshapes=" << descriptor->getBlendShapeChannelIndicesForLOD(lod).size()
                  << " animated_maps=" << descriptor->getAnimatedMapIndicesForLOD(lod).size()
                  << '\n';
        for (std::uint16_t mesh : descriptor->getMeshIndicesForLOD(lod)) {
            std::cout << "lod[" << lod << "].mesh[" << mesh << "]="
                      << view(descriptor->getMeshName(mesh)) << " vertices="
                      << descriptor->getVertexPositionCount(mesh)
                      << " faces=" << descriptor->getFaceCount(mesh) << '\n';
        }
    }

    if (names) {
        std::vector<std::string_view> values;
        values.reserve(descriptor->getRawControlCount());
        for (std::uint16_t i = 0; i < descriptor->getRawControlCount(); ++i) {
            values.push_back(view(descriptor->getRawControlName(i)));
        }
        print_list("raw_control", values);

        values.clear();
        values.reserve(descriptor->getJointCount());
        for (std::uint16_t i = 0; i < descriptor->getJointCount(); ++i) {
            values.push_back(view(descriptor->getJointName(i)));
        }
        print_list("joint", values);
        std::cout << "joint_parents=";
        for (std::uint16_t i = 0; i < descriptor->getJointCount(); ++i) {
            if (i != 0) {
                std::cout << ',';
            }
            std::cout << descriptor->getJointParentIndex(i);
        }
        std::cout << '\n';

        values.clear();
        values.reserve(descriptor->getBlendShapeChannelCount());
        for (std::uint16_t i = 0; i < descriptor->getBlendShapeChannelCount(); ++i) {
            values.push_back(view(descriptor->getBlendShapeChannelName(i)));
        }
        print_list("blendshape", values);

        values.clear();
        values.reserve(descriptor->getAnimatedMapCount());
        for (std::uint16_t i = 0; i < descriptor->getAnimatedMapCount(); ++i) {
            values.push_back(view(descriptor->getAnimatedMapName(i)));
        }
        print_list("animated_map", values);

        values.clear();
        values.reserve(descriptor->getMeshCount());
        for (std::uint16_t i = 0; i < descriptor->getMeshCount(); ++i) {
            values.push_back(view(descriptor->getMeshName(i)));
        }
        print_list("mesh", values);
    }
    return 0;
}
