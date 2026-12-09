cmake_minimum_required(VERSION 3.24)
project(strata VERSION 0.1.75.2 LANGUAGES CXX)

set(STRATA_BACKEND "hip" CACHE STRING "Workstation engine backend")
if(NOT STRATA_BACKEND STREQUAL "hip")
  message(FATAL_ERROR "Unsupported STRATA_BACKEND=${STRATA_BACKEND}; the Workstation engine uses hip")
endif()

include(cmake/workstation.cmake)
