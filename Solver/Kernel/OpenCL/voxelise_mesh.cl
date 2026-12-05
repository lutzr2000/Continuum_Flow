inline float edge_function(const float2 a, const float2 b, const float2 p) {
    return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
}

inline int
conservative_edge_test(const float2 a, const float2 b, const float2 p, const float orientation, const float half_delta);

#include "sparse_managment.cl"

inline void mark_sparse_voxel(__global uchar *mask,
                              __global float *velocity_x,
                              __global float *velocity_y,
                              __global float *velocity_z,
                              __global const int *index_tile_map,
                              const int3 position,
                              const int tiles_y,
                              const int tiles_z,
                              const int write_velocity,
                              const float16 velocity) {
    const SparseCell cell = get_sparse_cell_at(index_tile_map, position.x, position.y, position.z, tiles_y, tiles_z);
    if (!cell.valid)
        return;
    mask[cell.cell_index] = 1;
    if (write_velocity) {
        velocity_x[cell.cell_index] =
            velocity.s0 * position.x + velocity.s1 * position.y + velocity.s2 * position.z + velocity.s3;
        velocity_y[cell.cell_index] =
            velocity.s4 * position.x + velocity.s5 * position.y + velocity.s6 * position.z + velocity.s7;
        velocity_z[cell.cell_index] =
            velocity.s8 * position.x + velocity.s9 * position.y + velocity.sa * position.z + velocity.sb;
    }
}

__kernel void merge_solid_sparse(__global const uint *solid_mask,
                                 __global uchar *mask,
                                 __global float *velocity_x,
                                 __global float *velocity_y,
                                 __global float *velocity_z,
                                 __global const int *index_tile_map,
                                 const int voxel_count,
                                 const int size_y,
                                 const int size_z,
                                 const int offset_x,
                                 const int offset_y,
                                 const int offset_z,
                                 const int tiles_x,
                                 const int tiles_y,
                                 const int tiles_z,
                                 const int write_velocity,
                                 const float v00,
                                 const float v01,
                                 const float v02,
                                 const float v03,
                                 const float v10,
                                 const float v11,
                                 const float v12,
                                 const float v13,
                                 const float v20,
                                 const float v21,
                                 const float v22,
                                 const float v23) {
    const int index = get_global_id(0);
    if (index >= voxel_count || (solid_mask[index >> 5] & (1u << (index & 31))) == 0u)
        return;
    const int plane = size_y * size_z;
    const int i = index / plane;
    const int remainder = index - i * plane;
    const int j = remainder / size_z;
    const int k = remainder - j * size_z;
    const int3 cell = (int3)(i + offset_x, j + offset_y, k + offset_z);
    if (cell.x < 0 || cell.y < 0 || cell.z < 0 || cell.x >= tiles_x * TILE_SIZE || cell.y >= tiles_y * TILE_SIZE ||
        cell.z >= tiles_z * TILE_SIZE)
        return;
    const float16 velocity =
        (float16)(v00, v01, v02, v03, v10, v11, v12, v13, v20, v21, v22, v23, 0.0f, 0.0f, 0.0f, 0.0f);
    mark_sparse_voxel(mask, velocity_x, velocity_y, velocity_z, index_tile_map, cell, tiles_y, tiles_z, write_velocity,
                      velocity);
}

__kernel void voxelise_deforming(__global const float *triangles,
                                 __global uchar *mask,
                                 __global float *velocity_x,
                                 __global float *velocity_y,
                                 __global float *velocity_z,
                                 __global const int *index_tile_map,
                                 const int triangle_count,
                                 const int tiles_x,
                                 const int tiles_y,
                                 const int tiles_z,
                                 const float delta,
                                 const float ox,
                                 const float oy,
                                 const float oz,
                                 const int write_velocity,
                                 const float v00,
                                 const float v01,
                                 const float v02,
                                 const float v03,
                                 const float v10,
                                 const float v11,
                                 const float v12,
                                 const float v13,
                                 const float v20,
                                 const float v21,
                                 const float v22,
                                 const float v23) {
    const int triangle_index = get_global_id(0);
    if (triangle_index >= triangle_count)
        return;
    const int base = triangle_index * 9;

    const float3 a = vload3(0, triangles + base);
    const float3 b = vload3(0, triangles + base + 3);
    const float3 c = vload3(0, triangles + base + 6);

    const float3 normal = cross(b - a, c - a);
    const float3 abs_normal = fabs(normal);
    const int axis =
        abs_normal.x >= abs_normal.y && abs_normal.x >= abs_normal.z ? 0 : (abs_normal.y >= abs_normal.z ? 1 : 2);
    if (normal[axis] == 0.0f)
        return;

    const int u_axis = (axis + 1) % 3;
    const int v_axis = (axis + 2) % 3;

    const float3 origin = (float3)(ox, oy, oz);
    const int3 sizes = (int3)(tiles_x, tiles_y, tiles_z) * TILE_SIZE;
    const float half_delta = 0.5f * delta;

    const float2 pa = (float2)(a[u_axis], a[v_axis]);
    const float2 pb = (float2)(b[u_axis], b[v_axis]);
    const float2 pc = (float2)(c[u_axis], c[v_axis]);

    const float orientation = edge_function(pa, pb, pc) >= 0.0f ? 1.0f : -1.0f;
    const float plane_extent = 0.5f + 0.5f * (abs_normal[u_axis] + abs_normal[v_axis]) / abs_normal[axis];

    const int u_min =
        max(0, (int)floor((fmin(a[u_axis], fmin(b[u_axis], c[u_axis])) - half_delta - origin[u_axis]) / delta));
    const int u_max =
        min(sizes[u_axis] - 1,
            (int)ceil((fmax(a[u_axis], fmax(b[u_axis], c[u_axis])) + half_delta - origin[u_axis]) / delta));
    const int v_min =
        max(0, (int)floor((fmin(a[v_axis], fmin(b[v_axis], c[v_axis])) - half_delta - origin[v_axis]) / delta));
    const int v_max =
        min(sizes[v_axis] - 1,
            (int)ceil((fmax(a[v_axis], fmax(b[v_axis], c[v_axis])) + half_delta - origin[v_axis]) / delta));

    const float16 velocity =
        (float16)(v00, v01, v02, v03, v10, v11, v12, v13, v20, v21, v22, v23, 0.0f, 0.0f, 0.0f, 0.0f);

    for (int u = u_min; u <= u_max; ++u) {
        const float pu = origin[u_axis] + (float)u * delta;
        for (int v = v_min; v <= v_max; ++v) {
            const float pv = origin[v_axis] + (float)v * delta;
            const float2 p = (float2)(pu, pv);

            if (!conservative_edge_test(pa, pb, p, orientation, half_delta) ||
                !conservative_edge_test(pb, pc, p, orientation, half_delta) ||
                !conservative_edge_test(pc, pa, p, orientation, half_delta))
                continue;

            const float plane =
                a[axis] - (normal[u_axis] * (pu - a[u_axis]) + normal[v_axis] * (pv - a[v_axis])) / normal[axis];

            const float grid = (plane - origin[axis]) / delta;

            const int w_min = max(0, (int)ceil(grid - plane_extent - 1.0e-5f));
            const int w_max = min(sizes[axis] - 1, (int)floor(grid + plane_extent + 1.0e-5f));

            for (int w = w_min; w <= w_max; ++w) {
                int3 cell;

                cell[axis] = w;
                cell[u_axis] = u;
                cell[v_axis] = v;

                mark_sparse_voxel(mask, velocity_x, velocity_y, velocity_z, index_tile_map, cell, tiles_y, tiles_z,
                                  write_velocity, velocity);
                int3 inward = cell;

                inward[axis] += normal[axis] > 0.0f ? -1 : 1;

                if (inward[axis] >= 0 && inward[axis] < sizes[axis])
                    mark_sparse_voxel(mask, velocity_x, velocity_y, velocity_z, index_tile_map, inward, tiles_y,
                                      tiles_z, write_velocity, velocity);
            }
        }
    }
}

inline int conservative_edge_test(
    const float2 a, const float2 b, const float2 p, const float orientation, const float half_delta) {
    const float2 edge = b - a;
    const float support = half_delta * (fabs(edge.x) + fabs(edge.y));
    return orientation * edge_function(a, b, p) + support >= 0.0f;
}

inline void
mark_voxel(volatile __global uint *mask, const int i, const int j, const int k, const int size_y, const int size_z) {
    const int index = (i * size_y + j) * size_z + k;
    atomic_or(mask + (index >> 5), 1u << (index & 31));
}

inline int top_left_edge(const float2 a, const float2 b) {
    const float2 edge = b - a;
    return edge.y > 0.0f || (edge.y == 0.0f && edge.x < 0.0f);
}

__kernel void voxelise_crossings_x(__global const float *triangles,
                                   volatile __global uint *crossing_mask,
                                   const int triangle_count,
                                   const int size_x,
                                   const int size_y,
                                   const int size_z,
                                   const float delta,
                                   const float ox,
                                   const float oy,
                                   const float oz) {
    /* Emit one parity event for every exact +X ray/triangle intersection.
       The top-left rule makes the two triangles incident to a projected edge
       mutually exclusive, so shared edges cannot toggle parity twice. */
    const int triangle_index = get_global_id(0);
    if (triangle_index >= triangle_count)
        return;

    const int base = triangle_index * 9;
    const float3 a3 = vload3(0, triangles + base);
    float3 b3 = vload3(0, triangles + base + 3);
    float3 c3 = vload3(0, triangles + base + 6);
    float2 a = a3.yz;
    float2 b = b3.yz;
    float2 c = c3.yz;
    float area = edge_function(a, b, c);
    if (area == 0.0f)
        return;
    if (area < 0.0f) {
        const float3 swap3 = b3;
        b3 = c3;
        c3 = swap3;
        b = b3.yz;
        c = c3.yz;
        area = -area;
    }

    const int j_min = max(0, (int)ceil((fmin(a.x, fmin(b.x, c.x)) - oy) / delta));
    const int j_max = min(size_y - 1, (int)floor((fmax(a.x, fmax(b.x, c.x)) - oy) / delta));
    const int k_min = max(0, (int)ceil((fmin(a.y, fmin(b.y, c.y)) - oz) / delta));
    const int k_max = min(size_z - 1, (int)floor((fmax(a.y, fmax(b.y, c.y)) - oz) / delta));

    for (int j = j_min; j <= j_max; ++j) {
        for (int k = k_min; k <= k_max; ++k) {
            const float2 p = (float2)(oy + (float)j * delta, oz + (float)k * delta);
            const float e0 = edge_function(a, b, p);
            const float e1 = edge_function(b, c, p);
            const float e2 = edge_function(c, a, p);
            if ((e0 < 0.0f || (e0 == 0.0f && !top_left_edge(a, b))) ||
                (e1 < 0.0f || (e1 == 0.0f && !top_left_edge(b, c))) ||
                (e2 < 0.0f || (e2 == 0.0f && !top_left_edge(c, a))))
                continue;

            const float wa = e1 / area;
            const float wb = e2 / area;
            const float wc = e0 / area;
            const float intersection_x = wa * a3.x + wb * b3.x + wc * c3.x;
            const int i = (int)ceil((intersection_x - ox) / delta - 1.0e-6f);
            if (i >= 0 && i < size_x) {
                const int index = (i * size_y + j) * size_z + k;
                atomic_xor(crossing_mask + (index >> 5), 1u << (index & 31));
            }
        }
    }
}

__kernel void fill_volume_x(volatile __global uint *surface_mask,
                            __global const uint *crossing_mask,
                            const int size_x,
                            const int size_y,
                            const int size_z) {
    /*
    Fill a mesh surface shell along the x-axis.
    */
    const int j = get_global_id(0);
    const int k = get_global_id(1);

    if (j >= size_y || k >= size_z)
        return;

    int inside = 0;
    for (int i = 0; i < size_x; ++i) {
        const int index = (i * size_y + j) * size_z + k;
        if ((crossing_mask[index >> 5] & (1u << (index & 31))) != 0u)
            inside = !inside;
        if (inside)
            atomic_or(surface_mask + (index >> 5), 1u << (index & 31));
    }
}

__kernel void voxelise_static(__global const float *triangles,
                              volatile __global uint *mask,
                              const int triangle_count,
                              const int size_x,
                              const int size_y,
                              const int size_z,
                              const float delta,
                              const float ox,
                              const float oy,
                              const float oz) {
    /*
    Triangle-driven conservative surface voxelization. Each work-item handles
    one triangle and scans only its dominant-axis 2-D projection.
    */
    const int triangle_index = get_global_id(0);

    if (triangle_index >= triangle_count)
        return;

    const int base = triangle_index * 9;
    const float3 a = (float3)(triangles[base + 0], triangles[base + 1], triangles[base + 2]);
    const float3 b = (float3)(triangles[base + 3], triangles[base + 4], triangles[base + 5]);
    const float3 c = (float3)(triangles[base + 6], triangles[base + 7], triangles[base + 8]);
    const float3 normal = cross(b - a, c - a);
    const float3 abs_normal = fabs(normal);

    int axis;

    if (abs_normal.x >= abs_normal.y && abs_normal.x >= abs_normal.z)
        axis = 0;
    else if (abs_normal.y >= abs_normal.z)
        axis = 1;
    else
        axis = 2;

    if (normal[axis] == 0.0f)
        return;

    const int u_axis = (axis + 1) % 3;
    const int v_axis = (axis + 2) % 3;
    const float3 origin = (float3)(ox, oy, oz);
    const int3 sizes = (int3)(size_x, size_y, size_z);
    const float half_delta = 0.5f * delta;
    const float2 projected_a = (float2)(a[u_axis], a[v_axis]);
    const float2 projected_b = (float2)(b[u_axis], b[v_axis]);
    const float2 projected_c = (float2)(c[u_axis], c[v_axis]);
    const float orientation = edge_function(projected_a, projected_b, projected_c) >= 0.0f ? 1.0f : -1.0f;
    const float plane_grid_extent = 0.5f + 0.5f * (abs_normal[u_axis] + abs_normal[v_axis]) / abs_normal[axis];

    const float min_u = fmin(a[u_axis], fmin(b[u_axis], c[u_axis])) - half_delta;
    const float max_u = fmax(a[u_axis], fmax(b[u_axis], c[u_axis])) + half_delta;
    const float min_v = fmin(a[v_axis], fmin(b[v_axis], c[v_axis])) - half_delta;
    const float max_v = fmax(a[v_axis], fmax(b[v_axis], c[v_axis])) + half_delta;

    const int u_min = max(0, (int)floor((min_u - origin[u_axis]) / delta));
    const int u_max = min(sizes[u_axis] - 1, (int)ceil((max_u - origin[u_axis]) / delta));
    const int v_min = max(0, (int)floor((min_v - origin[v_axis]) / delta));
    const int v_max = min(sizes[v_axis] - 1, (int)ceil((max_v - origin[v_axis]) / delta));

    for (int u = u_min; u <= u_max; ++u) {
        const float position_u = origin[u_axis] + (float)u * delta;

        for (int v = v_min; v <= v_max; ++v) {
            const float position_v = origin[v_axis] + (float)v * delta;
            const float2 projected_position = (float2)(position_u, position_v);

            if (!conservative_edge_test(projected_a, projected_b, projected_position, orientation, half_delta) ||
                !conservative_edge_test(projected_b, projected_c, projected_position, orientation, half_delta) ||
                !conservative_edge_test(projected_c, projected_a, projected_position, orientation, half_delta))
                continue;

            const float plane_position =
                a[axis] -
                (normal[u_axis] * (position_u - a[u_axis]) + normal[v_axis] * (position_v - a[v_axis])) / normal[axis];

            const float grid_position = (plane_position - origin[axis]) / delta;
            const int w_min = max(0, (int)ceil(grid_position - plane_grid_extent - 1.0e-5f));
            const int w_max = min(sizes[axis] - 1, (int)floor(grid_position + plane_grid_extent + 1.0e-5f));

            for (int w = w_min; w <= w_max; ++w) {
                int3 grid_position_3d;
                grid_position_3d[axis] = w;
                grid_position_3d[u_axis] = u;
                grid_position_3d[v_axis] = v;

                mark_voxel(mask, grid_position_3d.x, grid_position_3d.y, grid_position_3d.z, size_y, size_z);
            }
        }
    }
}
