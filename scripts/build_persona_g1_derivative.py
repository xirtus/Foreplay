#!/usr/bin/env python3
# SPDX-License-Identifier: MPL-2.0
"""Build a top-position derivative GLB from a G1 rest-space offset field."""
import argparse, hashlib, json, struct
import numpy as np

def load_glb(path):
    data = path.read_bytes()
    magic, version, size, json_size, kind = struct.unpack_from('<4sIII4s', data, 0)
    assert (magic, version, size, kind) == (b'glTF', 2, len(data), b'JSON')
    off = 20 + json_size
    bin_size, bin_kind = struct.unpack_from('<I4s', data, off)
    assert bin_kind == b'BIN\x00' and off + 8 + bin_size == size
    doc = json.loads(data[20:off].decode('utf-8'))
    binary = bytearray(data[off + 8:])
    return doc, binary

def glb_bytes(doc, binary):
    content = json.dumps(doc, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    content += b' ' * (-len(content) % 4)
    size = 28 + len(content) + len(binary)
    return (struct.pack('<4sIII4s', b'glTF', 2, size, len(content), b'JSON') + content
            + struct.pack('<I4s', len(binary), b'BIN\x00') + bytes(binary))

def accessor_span(doc, index):
    a = doc['accessors'][index]; bv = doc['bufferViews'][a['bufferView']]
    assert a['componentType'] == 5126 and a['type'] == 'VEC3' and a.get('count')
    stride = bv.get('byteStride')
    start = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
    return a, start, a['count'], stride

def read_vec3(doc, binary, index):
    a, start, count, stride = accessor_span(doc, index)
    step = stride or 12
    out = np.empty((count, 3), dtype=np.float32)
    for i in range(count):
        out[i] = np.frombuffer(binary, dtype='<f4', count=3, offset=start + i * step)
    return out

def write_vec3(binary, doc, index, array):
    a, start, count, stride = accessor_span(doc, index)
    assert array.shape == (count, 3) and array.dtype == np.float32
    step = stride or 12
    raw = array.astype('<f4').tobytes()
    for i in range(count):
        binary[start + i * step:start + i * step + 12] = raw[i*12:(i+1)*12]

def derive_normals(positions, triangles, old_normals, min_len=1e-12, flip_guard=True):
    fn = np.cross(positions[triangles[:, 1]] - positions[triangles[:, 0]],
                  positions[triangles[:, 2]] - positions[triangles[:, 0]]).astype(np.float64)
    acc = np.zeros((len(positions), 3), dtype=np.float64)
    for k in range(3):
        np.add.at(acc, triangles[:, k], fn)
    length = np.linalg.norm(acc, axis=1)
    out = np.zeros_like(positions, dtype=np.float32)
    fallback = np.zeros(len(positions), dtype=bool)
    valid = length > min_len
    out[valid] = (acc[valid] / length[valid, None]).astype(np.float32)
    if flip_guard:
        bad = valid & (np.sum(out.astype(np.float64) * old_normals.astype(np.float64), axis=1) <= 0)
        valid &= ~bad
    fallback[~valid] = True
    if fallback.any():
        norm = np.linalg.norm(old_normals, axis=1)
        out[fallback] = (old_normals[fallback] / np.maximum(norm[fallback, None], 1e-30)).astype(np.float32)
    return out, fallback

def top_primitive(doc, needle='tt101'):
    for mi, mesh in enumerate(doc['meshes']):
        if needle in (mesh.get('name') or ''):
            assert len(mesh['primitives']) == 1
            return mi, mesh['primitives'][0]
    raise SystemExit(f'no mesh contains {needle}')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('baseline_glb'); ap.add_argument('offsets_bin'); ap.add_argument('out_glb')
    ap.add_argument('receipt')
    args = ap.parse_args()
    from pathlib import Path
    baseline_path, offsets_path, out_path, receipt_path = map(Path, (args.baseline_glb, args.offsets_bin, args.out_glb, args.receipt))
    doc, binary = load_glb(baseline_path)
    base_bytes = baseline_path.read_bytes()
    base_sha = hashlib.sha256(base_bytes).hexdigest()
    mi, prim = top_primitive(doc)
    attrs = prim['attributes']
    pi, ni = attrs['POSITION'], attrs['NORMAL']
    pos0 = read_vec3(doc, binary, pi)
    norm0 = read_vec3(doc, binary, ni)
    offsets = np.frombuffer(offsets_path.read_bytes(), dtype='<f4').reshape(-1, 3).astype(np.float32)
    assert offsets.shape[0] == pos0.shape[0]
    new_pos = (pos0.astype(np.float64) + offsets.astype(np.float64)).astype(np.float32)
    triangles = np.array([list(doc['accessors'][prim['indices']]['count']*'')])  # placeholder overwritten below
    # read indices
    idx_acc = doc['accessors'][prim['indices']]; idx_bv = doc['bufferViews'][idx_acc['bufferView']]
    idx_off = idx_bv.get('byteOffset', 0) + idx_acc.get('byteOffset', 0)
    comp = {5121: 'u1', 5123: 'u2', 5125: 'u4'}[idx_acc['componentType']]
    raw_idx = np.frombuffer(binary, dtype='<'+comp, count=idx_acc['count'], offset=idx_off)
    triangles = raw_idx.reshape(-1, 3).astype(np.int64)

    new_norm, fallback = derive_normals(new_pos, triangles, norm0)

    # Rewrite the two accessors (in-place binary patch, same lengths).
    write_vec3(binary, doc, pi, new_pos)
    write_vec3(binary, doc, ni, new_norm)
    # Update POSITION min/max. glTF allows min/max only for POSITION; values are f32.
    doc['accessors'][pi]['min'] = [float(v) for v in new_pos.min(axis=0)]
    doc['accessors'][pi]['max'] = [float(v) for v in new_pos.max(axis=0)]
    out_bytes = glb_bytes(doc, binary)

    # Validation: compare binary ranges (same offsets after JSON reserialization? no: binary offset is independent).
    old_doc, old_binary = load_glb(baseline_path)
    out_doc, out_binary = load_glb(out_path) if False else (doc, binary)
    assert len(out_binary) == len(old_binary)
    # changed byte ranges in binary
    a1, s1, c1, st1 = accessor_span(doc, pi); a2, s2, c2, st2 = accessor_span(doc, ni)
    changed = np.zeros(len(binary), dtype=bool)
    step1 = st1 or 12; step2 = st2 or 12
    for i in range(c1): changed[s1 + i*step1:s1 + i*step1 + 12] = True
    for i in range(c2): changed[s2 + i*step2:s2 + i*step2 + 12] = True
    diff = np.frombuffer(bytes(binary), dtype=np.uint8) != np.frombuffer(bytes(old_binary), dtype=np.uint8)
    outside_diff = int(np.sum(diff & ~changed))
    inside_diff = int(np.sum(diff & changed))
    # JSON structural diff summary
    changed_json = []
    for k in doc['accessors'][pi]:
        if doc['accessors'][pi][k] != old_doc['accessors'][pi].get(k):
            changed_json.append(f'accessors[{pi}].{k}')
    same_json = json.dumps(doc, sort_keys=True) == json.dumps(old_doc, sort_keys=True)

    out_path.write_bytes(out_bytes)
    out_sha = hashlib.sha256(out_bytes).hexdigest()
    disp = np.linalg.norm(offsets.astype(np.float64), axis=1)*1000.0
    receipt = {
      'schema': 'foreplay.persona.g1-derivative-receipt/1',
      'baseline_glb': {'path': str(baseline_path), 'sha256': base_sha, 'bytes': len(base_bytes)},
      'offset_field': {'path': str(offsets_path), 'sha256': hashlib.sha256(offsets_path.read_bytes()).hexdigest(),
                       'bytes': offsets_path.stat().st_size, 'vertices': int(len(offsets)),
                       'max_offset_mm': float(disp.max()), 'mean_offset_mm': float(disp.mean()),
                       'median_offset_mm': float(np.median(disp)), 'moved_over_0.5mm': int((disp>0.5).sum()),
                       'moved_over_5mm': int((disp>5).sum())},
      'derivative_glb': {'path': str(out_path), 'sha256': out_sha, 'bytes': len(out_bytes)},
      'changed_accessors': {'top_position': pi, 'top_normal': ni},
      'changed_json_paths': sorted(changed_json),
      'binary_bytes_changed_inside_accessors': inside_diff,
      'binary_bytes_changed_outside_accessors': outside_diff,
      'binary_outside_changed_accessors_unchanged': outside_diff == 0,
      'json_other_fields_unchanged': (not same_json and sorted(changed_json) == [f'accessors[{pi}].max', f'accessors[{pi}].min']),
      'normal_method': 'area-weighted sum of incident cross-product face normals, normalised; fallback to normalised authored normal when the sum length <= 1e-12 or its dot with the authored normal is <= 0',
      'normal_fallback_vertices': int(fallback.sum()),
      'normal_fallback_vertex_indices_first_20': [int(i) for i in np.where(fallback)[0][:20]],
      'normal_unit_length_max_error': float(np.abs(np.linalg.norm(new_norm.astype(np.float64), axis=1)-1).max()),
      'position_max_offset_mm': float(disp.max()),
      'derived_normals_changed_vertices': int((np.abs(new_norm.astype(np.float64)-norm0.astype(np.float64)).max(axis=1) > 1e-6).sum()),
      'first_changed_binary_range': {'position_start': int(s1), 'position_bytes': int(c1*step1), 'normal_start': int(s2), 'normal_bytes': int(c2*step2)},
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=1))

if __name__ == '__main__':
    main()
