// Copyright © 2019-2023
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The trace DPI import by itself, with no include guard: dpi_util.vh declares it
// in the compilation unit, for modules, and each package that traces declares it
// in its own scope, as a package may not refer to compilation-unit items
// (IEEE 1800-2017 26.3). Every declaration names the same C function with the
// same signature, which the standard allows (35.5.4).
import "DPI-C" function void dpi_trace(input int level, input string format /*verilator sformat*/);
