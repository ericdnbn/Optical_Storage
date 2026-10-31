cmake_minimum_required(VERSION 3.18)
project(caustics_reference_parity LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

get_filename_component(DEFAULT_CAUSTICS_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(CAUSTICS_ROOT "${DEFAULT_CAUSTICS_ROOT}" CACHE PATH "Current caustics project root")
set(FCD_SOURCE_DIR "" CACHE PATH "Checked-out fast_caustic_design source directory")

if(NOT EXISTS "${CAUSTICS_ROOT}/src/ot_grid_solver.cpp" OR
   NOT EXISTS "${CAUSTICS_ROOT}/include/ot_grid_solver.hpp")
  message(FATAL_ERROR "CAUSTICS_ROOT must point to the caustics project root: ${CAUSTICS_ROOT}")
endif()
if(NOT EXISTS "${FCD_SOURCE_DIR}/otlib/otsolver_2dgrid.cpp" OR
   NOT EXISTS "${FCD_SOURCE_DIR}/otlib/transport_map.h")
  message(FATAL_ERROR "FCD_SOURCE_DIR must point to a checkout of dylanmsu/fast_caustic_design: ${FCD_SOURCE_DIR}")
endif()

find_package(Eigen3 REQUIRED)

# Compile precisely the two current-project OT files, rather than rely on
# previous library binaries or link in unnecessary Ceres/image dependencies.
add_library(parity_ours STATIC
  "${CAUSTICS_ROOT}/src/ot_grid_solver.cpp"
  "${CAUSTICS_ROOT}/src/ot_map.cpp"
)
target_include_directories(parity_ours PUBLIC "${CAUSTICS_ROOT}/include")
target_link_libraries(parity_ours PUBLIC Eigen3::Eigen)

# The upstream *numerical core* -- unchanged upstream files. No reference
# application, CImg, Ceres, or external data/image-loading is involved.
add_library(parity_upstream STATIC
  "${FCD_SOURCE_DIR}/otlib/surface_mesh/Surface_mesh.cpp"
  "${FCD_SOURCE_DIR}/otlib/transport_map.cpp"
  "${FCD_SOURCE_DIR}/otlib/otsolver_2dgrid.cpp"
  "${FCD_SOURCE_DIR}/otlib/details/line_search.cpp"
  "${FCD_SOURCE_DIR}/otlib/details/nested_dissection.cpp"
  "${FCD_SOURCE_DIR}/otlib/utils/bvh2d.cpp"
  "${FCD_SOURCE_DIR}/otlib/utils/rasterizer.cpp"
  "${FCD_SOURCE_DIR}/otlib/utils/stochastic_rasterizer.cpp"
  "${FCD_SOURCE_DIR}/otlib/utils/mesh_utils.cpp"
)
target_include_directories(parity_upstream PUBLIC
  "${FCD_SOURCE_DIR}/otlib"
  "${FCD_SOURCE_DIR}/extern"
)
target_link_libraries(parity_upstream PUBLIC Eigen3::Eigen)
# Both libraries intentionally use Eigen SimplicialLDLT. This avoids comparing
# CHOLMOD against Eigen or depending on upstream's older Cholmod CMake finder.
target_compile_definitions(parity_upstream PUBLIC HAS_CHOLMOD=0)

add_executable(reference_parity compare.cpp)
target_link_libraries(reference_parity PRIVATE parity_ours parity_upstream)

if(MSVC)
  target_compile_options(reference_parity PRIVATE /W4)
else()
  target_compile_options(reference_parity PRIVATE -Wall -Wextra -Wpedantic)
endif()
