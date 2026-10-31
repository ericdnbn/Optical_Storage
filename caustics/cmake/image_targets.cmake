# Include from your existing root CMakeLists.txt, after the caustics library:
# include(cmake/image_targets.cmake)
add_executable(optimize_image examples/optimize_image.cpp)
target_link_libraries(optimize_image PRIVATE caustics)