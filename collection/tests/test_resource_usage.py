import unittest
from pamm.resource_usage import gpu_bytes, gpu_runtime


class GPUReportTest(unittest.TestCase):
    def test_only_current_process_and_unknown_is_not_zero(self):
        xml='<nvidia_smi_log><gpu><processes><process_info><pid>20</pid><used_memory>24 MiB</used_memory></process_info><process_info><pid>30</pid><used_memory>90 MiB</used_memory></process_info></processes></gpu></nvidia_smi_log>'
        self.assertEqual(gpu_bytes(xml,20),24*1024**2)
        self.assertIsNone(gpu_bytes(xml,99))
        self.assertIsNone(gpu_bytes(xml.replace('24 MiB','N/A'),20))

    def test_driver_evidence_does_not_require_process_memory(self):
        xml='<nvidia_smi_log><driver_version>580.178.04</driver_version><gpu><product_name>GPU</product_name><uuid>GPU-one</uuid><gsp_firmware_version>580.178.04</gsp_firmware_version></gpu></nvidia_smi_log>'
        self.assertIsNone(gpu_bytes(xml,20))
        runtime=gpu_runtime(xml)
        self.assertEqual(runtime['driver_version'],'580.178.04')
        self.assertEqual(runtime['devices'][0]['gsp_firmware_version'],'580.178.04')
        self.assertIsNone(runtime['cuda_version'])
