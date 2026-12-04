/* gpu_roots_team.cu: the team step kernels of the roots (gpu_roots_team.cuh)
   for groups of TPI = 2 .. 32 threads (the solo ones are in
   gpu_roots_solo.cuh); compiled apart from gpu_roots.cu.

  Copyright 2026 Greg Childers

  This program is free software; you can redistribute it and/or modify it
  under the terms of the GNU General Public License as published by the
  Free Software Foundation; either version 3 of the License, or (at your
  option) any later version.

  This program is distributed in the hope that it will be useful, but WITHOUT
  ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
  FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License for
  more details.

  You should have received a copy of the GNU General Public License along
  with this program; see the file COPYING.  If not, write to the Free
  Software Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA
  02111-1307, USA.
*/

#include <stdint.h>
#include "gpu_roots_team.cuh"

/* the L of gpu_roots.cu's rt_Ls */
rt_step_fn
rt_team_step (uint32_t L)
{
  switch (L)
    {
#define RT_TEAM_CASE(l) case l: return l <= GPU_ROOTS_MAX_L ? rt_tstep_kernel<(l <= GPU_ROOTS_MAX_L ? l : 1)> : NULL;
      RT_TEAM_CASE (1)
      RT_TEAM_CASE (2)
      RT_TEAM_CASE (3)
      RT_TEAM_CASE (4)
      RT_TEAM_CASE (5)
      RT_TEAM_CASE (6)
      RT_TEAM_CASE (8)
      RT_TEAM_CASE (9)
      RT_TEAM_CASE (12)
      RT_TEAM_CASE (16)
      RT_TEAM_CASE (17)
      RT_TEAM_CASE (24)
#undef RT_TEAM_CASE
    default:
      return NULL;
    }
}
