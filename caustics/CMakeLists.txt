
cmake_minimum_required(VERSION 3.18)

project(caustics LANGUAGES C CXX)

include(CTest)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Eigen3 REQUIRED)
find_package(Ceres REQUIRED)
find_package(PNG REQUIRED)
find_package(JPEG REQUIRED)

add_library(caustics STATIC
    src/transport.cpp
    src/ot_grid_solver.cpp
    src/ot_map.cpp
    src/surface_normals.cpp
    src/surface_reconstruction.cpp
    src/surface_optimization.cpp
)

target_sources(caustics PRIVATE
    src/reference_surface_mesh.cpp
    src/reference_image.cpp
)

target_link_libraries(caustics PUBLIC
    PNG::PNG
    JPEG::JPEG
)

add_executable(test_42_surface_optimization
    tests/test_42_surface_optimization.cpp
)

target_link_libraries(test_42_surface_optimization
    PRIVATE caustics
)

add_executable(test_43_reference_inputs
    tests/test_43_reference_inputs.cpp
)

target_link_libraries(test_43_reference_inputs
    PRIVATE caustics
)

target_include_directories(caustics PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(caustics PUBLIC
    Eigen3::Eigen
    Ceres::ceres
)

add_executable(test_41_surface_reconstruction
    tests/test_41_surface_reconstruction.cpp
)

target_link_libraries(test_41_surface_reconstruction
    PRIVATE caustics
)

add_executable(test_44_ot_parity
    tests/test_44_ot_parity.cpp
)

target_link_libraries(test_44_ot_parity
    PRIVATE caustics
)

add_executable(test_45_index_benchmark
    tests/test_45_index_benchmark.cpp
)

target_link_libraries(test_45_index_benchmark
    PRIVATE caustics
)

if(TARGET SuiteSparse::CHOLMOD)
    target_link_libraries(caustics
        PRIVATE SuiteSparse::CHOLMOD
    )
    target_compile_definitions(caustics
        PRIVATE CAUSTICS_USE_CHOLMOD=1
    )
endif()
# Register the already-defined test executables with CTest.
if(BUILD_TESTING)
    foreach(test_name IN ITEMS
        test_41_surface_reconstruction
        test_42_surface_optimization
        test_43_reference_inputs
        test_44_ot_parity
        test_45_index_benchmark
    )
        add_test(NAME ${test_name} COMMAND ${test_name})
    endforeach()
endif()

# The two earlier OT tests are optional because older checkouts may not
# have their source files yet. Register them when they are present.
if(BUILD_TESTING)
    foreach(test_name IN ITEMS test_39_ot_map test_40_transport_validation)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/${test_name}.cpp")
            add_executable(${test_name} tests/${test_name}.cpp)
            target_link_libraries(${test_name} PRIVATE caustics)
            add_test(NAME ${test_name} COMMAND ${test_name})
        endif()
    endforeach()
endif()

include(cmake/mesh_export_targets.cmake)

include(cmake/image_targets.cmake)
# Update 1C post-refinement diagnostic (OT-only, no Ceres execution)
include(cmake/ot_diagnostic_targets.cmake)
