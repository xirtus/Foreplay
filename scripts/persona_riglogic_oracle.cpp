// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
//
// Offline reference driver for Epic's MIT-licensed OpenRigLogic.
// Usage: persona_riglogic_oracle file.dna [raw-control-name ...]

#include <riglogic/RigLogic.h>

#include <cstddef>
#include <cstdint>
#include <cmath>
#include <iostream>
#include <string_view>
#include <vector>

static bool report_changes(
    const char* label, const std::vector<float>& neutral, rl4::ConstArrayView<float> pose) {
    if (neutral.size() != pose.size()) {
        std::cerr << label << " output count changed\n";
        return false;
    }
    size_t affected = 0;
    for (size_t i = 0; i < neutral.size(); ++i) {
        if (!std::isfinite(neutral[i]) || !std::isfinite(pose[i])) {
            std::cerr << label << " contains nonfinite output\n";
            return false;
        }
        affected += std::abs(neutral[i] - pose[i]) > 1e-6f;
    }
    std::cout << ' ' << label << '=' << affected << '/' << pose.size();
    return true;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: persona_riglogic_oracle file.dna [raw-control-name ...]\n";
        return 2;
    }

    const auto stream = rl4::makeScoped<rl4::FileStream>(
        argv[1], rl4::FileStream::AccessMode::Read, rl4::FileStream::OpenMode::Binary);
    const auto reader = rl4::makeScoped<rl4::BinaryStreamReader>(stream.get());
    reader->read();
    if (!rl4::Status::isOk()) {
        std::cerr << rl4::Status::get().message << '\n';
        return 1;
    }
    std::cout << "lods=" << reader->getLODCount()
              << " joints=" << reader->getJointCount()
              << " raw=" << reader->getRawControlCount()
              << " psd=" << reader->getPSDCount()
              << " blendshapes=" << reader->getBlendShapeChannelCount()
              << " animated_maps=" << reader->getAnimatedMapCount() << '\n';
    for (uint16_t lod = 0; lod < reader->getLODCount(); ++lod) {
        const auto meshes = reader->getMeshIndicesForLOD(lod);
        uint64_t positions = 0;
        uint64_t faces = 0;
        for (const auto mesh : meshes) {
            positions += reader->getVertexPositionCount(mesh);
            faces += reader->getFaceCount(mesh);
        }
        std::cout << "lod=" << lod << " meshes=" << meshes.size()
                  << " positions=" << positions << " faces=" << faces << '\n';
    }

    const auto rig = rl4::makeScoped<rl4::RigLogic>(reader.get());
    const auto instance = rl4::makeScoped<rl4::RigInstance>(rig.get());
    for (int arg = 2; arg < argc; ++arg) {
        const std::string_view wanted(argv[arg]);
        auto control = uint16_t{0};
        for (; control < reader->getRawControlCount(); ++control) {
            const auto name = reader->getRawControlName(control);
            if (wanted == std::string_view(name.data(), name.size())) {
                break;
            }
        }
        if (control == reader->getRawControlCount()) {
            std::cerr << "Unknown raw control " << wanted << '\n';
            return 2;
        }
        for (uint16_t lod = 0; lod < reader->getLODCount(); ++lod) {
            instance->setLOD(lod);
            instance->setRawControl(control, 0.0f);
            rig->calculate(instance.get());
            const auto joints = instance->getJointOutputs();
            const auto shapes = instance->getBlendShapeOutputs();
            const auto maps = instance->getAnimatedMapOutputs();
            const std::vector<float> neutralJoints(joints.begin(), joints.end());
            const std::vector<float> neutralShapes(shapes.begin(), shapes.end());
            const std::vector<float> neutralMaps(maps.begin(), maps.end());
            instance->setRawControl(control, 1.0f);
            rig->calculate(instance.get());
            std::cout << wanted << " lod=" << lod;
            if (!report_changes("joints", neutralJoints, instance->getJointOutputs())
                || !report_changes("blendshapes", neutralShapes, instance->getBlendShapeOutputs())
                || !report_changes("animated_maps", neutralMaps, instance->getAnimatedMapOutputs())) {
                return 1;
            }
            std::cout << '\n';
        }
        instance->setRawControl(control, 0.0f);
    }
    return 0;
}
