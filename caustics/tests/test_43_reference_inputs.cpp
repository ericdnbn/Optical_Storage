#include "reference_image.hpp"
#include "reference_surface_mesh.hpp"

#include <cmath>
#include <cstdio>
#include <png.h>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace caustics;

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void near(double a, double b, double tol, const char* message) {
    require(std::abs(a-b) <= tol, message);
}
void mesh_sampling() {
    const auto mesh = make_reference_surface_mesh(4, 4, 1.0, 1.0);
    require(mesh.vertices.size()==16, "Expected 4x4 vertices");
    require(mesh.triangles.size()==18, "Expected 18 triangles");
    near(mesh.vertices.front().x,0.25,1e-14,"Wrong boundary inset X");
    near(mesh.vertices.front().y,0.25,1e-14,"Wrong boundary inset Y");
    near(mesh.vertices.back().x,0.75,1e-14,"Wrong opposite boundary X");
    near(mesh.vertices.back().y,0.75,1e-14,"Wrong opposite boundary Y");
    require(mesh.triangles[0] == std::array<std::size_t,3>{0,1,4},
            "Unexpected first triangle");
    require(mesh.triangles[1] == std::array<std::size_t,3>{4,1,5},
            "Unexpected second triangle");

    // OT grid is separate: 2x2 CELLS vs 4x4 surface VERTICES.
    GridMap2D identity;
    identity.cells_x=2; identity.cells_y=2;
    for (int y=0;y<=2;++y) for (int x=0;x<=2;++x) {
        const Point2D p{double(x)/2,double(y)/2};
        identity.source_vertices.push_back(p);
        identity.mapped_vertices.push_back(p);
    }
    const auto targets = sample_reference_target_points(mesh,identity,1.5);
    require(targets.size()==16,"Incorrect sampled destination count");
    for (std::size_t i=0;i<targets.size();++i) {
        near(targets[i].x,mesh.vertices[i].x,1e-11,"Identity transport moved X");
        near(targets[i].y,mesh.vertices[i].y,1e-11,"Identity transport moved Y");
        near(targets[i].z,1.5,1e-14,"Incorrect projection plane");
    }
    // A shorter physical throw must actually change the target Z coordinates
    // passed into inverse Snell and Ceres surface reconstruction.
    const auto shorter = sample_reference_target_points(mesh, identity, 0.20);
    const auto longer = sample_reference_target_points(mesh, identity, 0.30);
    for (std::size_t i=0; i<shorter.size(); ++i) {
        near(shorter[i].z, 0.20, 1e-14, "0.20m throw was not applied");
        near(longer[i].z, 0.30, 1e-14, "0.30m throw was not applied");
        near(longer[i].z-shorter[i].z,0.10,1e-14,"Throw did not change optical destinations");
    }
    std::cout << "PASS 43.1 separate surface mesh / mapping sampling\n";
}
void png_decoder_round_trip() {
    const std::string filename = "test_43_reference_pixels.png";
    const std::uint8_t pixels[12] = {
        10,200,200, 20,200,200,
        30,200,200, 50,200,200
    };
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    image.width = 2;
    image.height = 2;
    image.format = PNG_FORMAT_RGB;
    require(png_image_write_to_file(&image,filename.c_str(),0,
                                    pixels,0,nullptr) != 0,
            "Could not write PNG fixture");
    const auto decoded = load_reference_image(filename);
    std::remove(filename.c_str());
    require(decoded.width == 2 && decoded.height == 2 && decoded.channels == 3,
            "PNG decoder returned incorrect shape");
    require(decoded.samples == std::vector<std::uint8_t>(pixels,pixels+12),
            "PNG decode modified channel samples");
    std::cout << "PASS 43.3 PNG decoding preserves 8-bit channel samples\n";
}
void density_preprocessing() {
    // First channel values laid out visually as:
    //   10  20
    //   30  50
    // Reference rotation yields:
    //   30  10
    //   50  20
    // Followed by minmax to [0,1].
    ReferenceImage rgb;
    rgb.width=2; rgb.height=2; rgb.channels=3;
    rgb.samples={10,200,200, 20,200,200, 30,200,200, 50,200,200};
    const auto result=prepare_reference_density(rgb);
    require(result.width==2 && result.height==2,"Incorrect density dimensions");
    near(result.values[0],0.5,1e-14,"Wrong rotated pixel 0");
    near(result.values[1],0.0,1e-14,"Wrong rotated pixel 1");
    near(result.values[2],1.0,1e-14,"Wrong rotated pixel 2");
    near(result.values[3],0.25,1e-14,"Wrong rotated pixel 3");
    const auto grid=make_reference_irradiance_grid(result);
    require(grid.values==result.values,"Irradiance adapter modified density");
    ReferenceImage constant{2,2,1,{5,5,5,5}};
    for (double x:prepare_reference_density(constant).values) {
        near(x,0.0,0.0,"Reference constant image must become zero");
    }
    std::cout << "PASS 43.2 first-channel density / orientation / minmax\n";
}
}
int main() {
    int passed=0;
    try { mesh_sampling(); ++passed; }
    catch(const std::exception& e) { std::cerr << "FAIL 43.1: " << e.what() << '\n'; }
    try { density_preprocessing(); ++passed; }
    catch(const std::exception& e) { std::cerr << "FAIL 43.2: " << e.what() << '\n'; }
    try { png_decoder_round_trip(); ++passed; }
    catch(const std::exception& e) { std::cerr << "FAIL 43.3: " << e.what() << '\n'; }
    std::cout << passed << "/3 tests passed\n";
    return passed==3?0:1;
}
