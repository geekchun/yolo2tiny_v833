/* axp_vcore.c - set AXP2101 dcdc3 (cpu supply) voltage via /dev/i2c-4.
 *
 * Usage:
 *   axp_vcore read              # read dcdc3 voltage
 *   axp_vcore write <mv>        # set dcdc3 voltage in millivolts
 *
 * AXP2101 dcdc3 voltage register 0x84:
 *   0x00 = 500mV, step 10mV up to 0x46 = 1220mV
 *   so reg = (mv - 500) / 10
 * Also toggles the voltage-change-enable bit (bit7 of 0x82/0x83?) if needed.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <linux/i2c.h>
#include <linux/i2c-dev.h>

#define AXP2101_SLAVE  0x34
#define DCDC3_VOUT     0x84    /* dcdc3 voltage register */

static int read_reg(int fd, __u8 reg)
{
	union i2c_smbus_data data;
	struct i2c_smbus_ioctl_data args;
	args.read_write = I2C_SMBUS_READ;
	args.command = reg;
	args.size = I2C_SMBUS_BYTE_DATA;
	args.data = &data;
	if (ioctl(fd, I2C_SMBUS, &args) < 0) {
		perror("i2c read");
		return -1;
	}
	return data.byte & 0xff;
}

static int write_reg(int fd, __u8 reg, __u8 val)
{
	union i2c_smbus_data data;
	struct i2c_smbus_ioctl_data args;
	data.byte = val;
	args.read_write = I2C_SMBUS_WRITE;
	args.command = reg;
	args.size = I2C_SMBUS_BYTE_DATA;
	args.data = &data;
	if (ioctl(fd, I2C_SMBUS, &args) < 0) {
		perror("i2c write");
		return -1;
	}
	return 0;
}

int main(int argc, char **argv)
{
	int fd = open("/dev/i2c-4", O_RDWR);
	if (fd < 0) {
		perror("open /dev/i2c-4");
		return 1;
	}
	/* I2C_SLAVE_FORCE: use the address even though the AXP2101 driver
	 * already owns this slave (0x0706); plain I2C_SLAVE returns busy. */
	if (ioctl(fd, I2C_SLAVE_FORCE, AXP2101_SLAVE) < 0) {
		perror("I2C_SLAVE_FORCE");
		return 1;
	}

	if (argc == 2 && strcmp(argv[1], "read") == 0) {
		int v = read_reg(fd, DCDC3_VOUT);
		if (v < 0) return 1;
		int mv = 500 + (v & 0x7f) * 10;
		printf("dcdc3 reg 0x%02X = %d mV\n", v, mv);
	} else if (argc == 3 && strcmp(argv[1], "write") == 0) {
		int mv = atoi(argv[2]);
		if (mv < 500 || mv > 1220) {
			printf("mv must be 500..1220\n");
			return 1;
		}
		int target = (mv - 500) / 10;
		int old = read_reg(fd, DCDC3_VOUT);
		if (old < 0) return 1;
		int cur = old & 0x7f;
		int old_mv = 500 + cur * 10;
		printf("old reg 0x%02X = %d mV\n", old, old_mv);
		/* ramp step by step (max STEP_MV per step, STEP_US delay between
		 * steps) so the dcdc output and PLLs track smoothly. A one-shot
		 * jump of 200mV+ right after boot spikes the rail and can kill
		 * the SoC; stepping avoids that. */
		const int STEP_MV = 30;		/* 30mV per step (3 LSBs of reg) */
		const int STEP_US = 20000;	/* 20ms settle per step */
		int dir = (target >= cur) ? 1 : -1;
		int step = STEP_MV / 10;	/* in register LSBs */
		while (cur != target) {
			int next = cur + dir * step;
			if (dir > 0 && next > target) next = target;
			if (dir < 0 && next < target) next = target;
			/* preserve bit7 (voltage-change-enable) */
			int newreg = (old & 0x80) | next;
			if (write_reg(fd, DCDC3_VOUT, newreg) < 0) return 1;
			usleep(STEP_US);
			cur = next;
		}
		/* read back */
		int v = read_reg(fd, DCDC3_VOUT);
		if (v >= 0)
			printf("new reg 0x%02X = %d mV (ramped %d -> %d mV)\n",
			       v, 500 + (v & 0x7f) * 10, old_mv, mv);
	} else {
		printf("usage: %s read|write <mv>\n", argv[0]);
		return 1;
	}
	close(fd);
	return 0;
}
