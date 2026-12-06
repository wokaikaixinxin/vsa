class Solution:
    def firstMissingPositive(self, nums: list[int]) -> int:
        n = len(nums)
        for i in range(n):
            while (1<=nums[i]<=n and nums[i] != nums[nums[i] - 1]):
                temp_idx = nums[i] - 1
                nums[i], nums[temp_idx] = nums[temp_idx], nums[i]
        for i in range(n):
            if nums[i] != i + 1:
                return i + 1
        return n + 1






if __name__ == '__main__':
    nums = [2,1]
    solution = Solution()
    res = solution.nums = solution.firstMissingPositive(nums)
    print(res)