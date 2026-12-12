/* gpu_roots_solo.cu: the roots' schoolbook kernels with one thread per
   instance (solo, see gpu_roots_sb.cuh), registered from the parts
   gpu_roots_solo1.cu .. gpu_roots_solo4.cu (gpu_roots_solo.cuh).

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

#include <string.h>
#include <stdint.h>
#include "gpu_roots_sb.cuh"

/* the parts (gpu_roots_soloP.cu) */
#define RT_SOLO_NPARTS 4
void rt_solo_part1 (rt_kset *t, const uint32_t *h);
void rt_solo_part2 (rt_kset *t, const uint32_t *h);
void rt_solo_part3 (rt_kset *t, const uint32_t *h);
void rt_solo_part4 (rt_kset *t, const uint32_t *h);
static void (*const rt_solo_parts[RT_SOLO_NPARTS]) (rt_kset *,
                                                   const uint32_t *) = {
  rt_solo_part1, rt_solo_part2, rt_solo_part3, rt_solo_part4 };

const rt_kset *
rt_solo_kset (uint32_t L)
{
  static rt_kset t[RT_SOLO_MAX_L + 1];
  static bool init = false;
  if (!init)
    {
      memset (t, 0, sizeof (t));
      for (auto f : rt_solo_parts)
        f (t, NULL);
      init = true;
    }
  return L <= RT_SOLO_MAX_L && t[L].step != NULL ? &t[L] : NULL;
}

void
rt_solo_modulus (const uint32_t *N, uint32_t L)
{
  uint32_t h[2 * RT_SOLO_MAX_L];
  memset (h, 0, sizeof (h));
  uint32_t c = 0;
  for (uint32_t k = 0; k < L && k < RT_SOLO_MAX_L; k++)
    {
      h[k] = N[k];
      h[RT_SOLO_MAX_L + k] = (N[k] << 1) | c;
      c = N[k] >> 31;
    }
  for (auto f : rt_solo_parts)
    f (NULL, h);
}
