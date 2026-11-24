# Optional diagnostic executable, distinct from the production optimizer.
add_executable(export_ot_destinations examples/export_ot_destinations.cpp)
target_link_libraries(export_ot_destinations PRIVATE caustics)
