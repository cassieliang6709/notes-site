#----------------------------------------------------------------
# Generated CMake target import file for configuration "Release".
#----------------------------------------------------------------

# Commands may need to know the format version.
set(CMAKE_IMPORT_FILE_VERSION 1)

# Import target "greet::greet" for configuration "Release"
set_property(TARGET greet::greet APPEND PROPERTY IMPORTED_CONFIGURATIONS RELEASE)
set_target_properties(greet::greet PROPERTIES
  IMPORTED_LINK_INTERFACE_LANGUAGES_RELEASE "CXX"
  IMPORTED_LOCATION_RELEASE "${_IMPORT_PREFIX}/lib/libgreet.a"
  )

list(APPEND _cmake_import_check_targets greet::greet )
list(APPEND _cmake_import_check_files_for_greet::greet "${_IMPORT_PREFIX}/lib/libgreet.a" )

# Commands beyond this point should not need to know the version.
set(CMAKE_IMPORT_FILE_VERSION)
