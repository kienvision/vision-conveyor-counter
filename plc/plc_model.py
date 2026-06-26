import sys, os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

import pymcprotocol
import time
from utils.logger import logger 


class PLC:
    def __init__(self, plc_ip="107.118.95.39", plc_port=2500):
        """Initialize the PLC connection with the given IP and port.
        
        Args:
            plc_ip (str): The IP address of the PLC.
            plc_port (int): The port number for the PLC connection.
        """
        self.plc_ip = plc_ip
        self.plc_port = plc_port
        
        self.pymc3e = pymcprotocol.Type3E()
        self.pymc3e.setaccessopt()
        self.pymc3e.soc_timeout = 3
        self.initialise()
        
    def initialise(self):
        """Attempt to connect once; caller retries if needed."""
        try:
            self.pymc3e.connect(self.plc_ip, self.plc_port)
            self.pymc3e.setaccessopt(commtype="binary", timer_sec=3)
            logger.info(f"PLC connected: {self.plc_ip}:{self.plc_port}")
        except Exception as e:
            logger.error(f"PLC connection failed: {e}")

    def close(self):
        """Close the connection to the PLC.
        
        This method will log a warning if the connection is already closed.
        """
        if self.pymc3e._is_connected:
            self.pymc3e.close()

    def reinitialise(self):
        """Reinitialize the connection to the PLC.
        
        This method closes the existing connection and attempts to reconnect.
        """
        self.close()  # Close the existing connection if open
        self.initialise()  # Attempt to reconnect

if __name__ == "__main__":
    plc = PLC("192.168.3.39", 4000)
    import time 

    # def read_plc_trigger(trigger_address, use_address):
    #     trigger = plc.pymc3e.batchread_bitunits(headdevice=trigger_address, readsize=1)[0]
    #     use = plc.pymc3e.batchread_bitunits(headdevice=use_address, readsize=1)[0]
    #     return trigger, use
    
    # plc.pymc3e.batchwrite_wordunits(headdevice="D108", values=[-100])

    wordunits_values = plc.pymc3e.batchread_wordunits(headdevice="D800", readsize=10)
    result = ''
    for num in wordunits_values:
        high = (num >> 8) & 0xFF  # byte cao
        low = num & 0xFF          # byte thấp
        result += chr(low) + chr(high)  # đảo lại thành little-endian → ASCII

    # Xoá các ký tự null '\x00' nếu có
    result = result.replace('\x00', '')
    print(result)