# This file is included as a CMakeLists.txt in reference_parity/surface_stage
cmake_minimum_required(VERSION 3.18)
project(caustics_surface_parity LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
get_filename_component(PARITY_DIR "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
get_filename_component(CAUSTICS_ROOT "${PARITY_DIR}/.." ABSOLUTE)
set(FCD_SOURCE_DIR "${PARITY_DIR}/_reference/fast_caustic_design" CACHE PATH "Pinned reference checkout")
if(NOT EXISTS "${FCD_SOURCE_DIR}/apps/normal_integration/mesh.cpp")
    message(FATAL_ERROR "Run existing reference_parity/run_comparison.sh first to clone reference")
endif()
find_package(Eigen3 REQUIRED)
find_package(Ceres REQUIRED)

# Current code is built from actual project files, not an old cached binary.
add_library(surface_parity_ours STATIC
 "${CAUSTICS_ROOT}/src/ot_grid_solver.cpp"
 "${CAUSTICS_ROOT}/src/ot_map.cpp"
 "${CAUSTICS_ROOT}/src/reference_surface_mesh.cpp"
 "${CAUSTICS_ROOT}/src/surface_normals.cpp"
 "${CAUSTICS_ROOT}/src/surface_reconstruction.cpp"
 "${CAUSTICS_ROOT}/src/surface_optimization.cpp"
)
target_include_directories(surface_parity_ours PUBLIC "${CAUSTICS_ROOT}/include")
target_link_libraries(surface_parity_ours PUBLIC Eigen3::Eigen Ceres::ceres)

add_executable(parity_surface_fixture "${PARITY_DIR}/surface_fixture.cpp")
target_include_directories(parity_surface_fixture PRIVATE "${PARITY_DIR}")
target_link_libraries(parity_surface_fixture PRIVATE surface_parity_ours)

add_executable(parity_our_surface "${PARITY_DIR}/ours_surface.cpp")
target_include_directories(parity_our_surface PRIVATE "${PARITY_DIR}")
target_link_libraries(parity_our_surface PRIVATE surface_parity_ours)

# Compile unchanged upstream Ceres and mesh implementations as a separate
# executable, avoiding class-name/ODR collisions with our own geometry library.
add_executable(parity_reference_surface
 "${PARITY_DIR}/reference_surface.cpp"
 "${FCD_SOURCE_DIR}/apps/normal_integration/mesh.cpp"
 "${FCD_SOURCE_DIR}/apps/normal_integration/normal_integration.cpp"
)
target_include_directories(parity_reference_surface PRIVATE
 "${PARITY_DIR}"
 "${FCD_SOURCE_DIR}/apps"
 "${FCD_SOURCE_DIR}/apps/normal_integration"
 "${FCD_SOURCE_DIR}/otlib"
 "${FCD_SOURCE_DIR}/extern"
)
target_link_libraries(parity_reference_surface PRIVATE Eigen3::Eigen Ceres::ceres)
