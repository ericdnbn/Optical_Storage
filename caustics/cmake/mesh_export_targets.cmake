# Include from the END of the main caustics/CMakeLists.txt using:
# include(cmake/mesh_export_targets.cmake)
target_sources(caustics PRIVATE src/mesh_export.cpp)

add_executable(test_46_mesh_export tests/test_46_mesh_export.cpp)
target_link_libraries(test_46_mesh_export PRIVATE caustics)

add_executable(optimize_vertical_line examples/optimize_vertical_line.cpp)
target_link_libraries(optimize_vertical_line PRIVATE caustics)

enable_testing()
add_test(NAME mesh_export_46 COMMAND test_46_mesh_export
         ${CMAKE_CURRENT_BINARY_DIR}/test_46_output)
